//! # Manifold Input (`manifold-input`)
//!
//! Remappable semantic action bindings (`assets/config/controls.toml`) and live cross-platform
//! gamepad polling (Xbox, DualSense, Switch Pro, Steam Deck via `gilrs`) with radial deadzones:
//! - [`InputAction`] & [`InputMap`]: Declarative TOML-serializable bindings mapping semantic
//!   gameplay & menu actions to key names and controller buttons.
//! - [`GamepadPoller`]: Zero-panic live controller state sampler safe on headless CI hosts.

#![forbid(unsafe_code)]

use gilrs::{Axis, Button, EventType, Gilrs};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

/// High-level semantic gameplay & engine actions remappable via `assets/config/controls.toml`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InputAction {
    MoveForward,
    MoveBackward,
    MoveLeft,
    MoveRight,
    Jump,
    Sprint,
    Crouch,
    PrimaryFire,
    SecondaryThrow,
    Interact,
    Flashlight,
    DropMarker,
    Pause,
    QuickSave,
    QuickLoad,
    NextLevel,
    PrevLevel,
    HotReload,
    MuteMusic,
}

/// Declarative remappable control configuration stored in `assets/config/controls.toml`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct InputMap {
    pub mouse_sensitivity: f32,
    pub gamepad_look_speed: f32,
    pub gamepad_deadzone: f32,
    pub invert_y: bool,
    pub bindings: BTreeMap<InputAction, Vec<String>>,
}

impl Default for InputMap {
    fn default() -> Self {
        let mut bindings = BTreeMap::new();
        let mut bind = |a: InputAction, keys: &[&str]| {
            bindings.insert(a, keys.iter().map(|s| (*s).to_string()).collect());
        };
        bind(InputAction::MoveForward, &["KeyW", "ArrowUp"]);
        bind(InputAction::MoveBackward, &["KeyS", "ArrowDown"]);
        bind(InputAction::MoveLeft, &["KeyA", "ArrowLeft"]);
        bind(InputAction::MoveRight, &["KeyD", "ArrowRight"]);
        bind(InputAction::Jump, &["Space", "GamepadSouth"]);
        bind(InputAction::Sprint, &["ShiftLeft", "ShiftRight", "GamepadLeftThumb"]);
        bind(InputAction::Crouch, &["ControlLeft", "KeyC", "GamepadEast"]);
        bind(InputAction::PrimaryFire, &["MouseLeft", "GamepadRightTrigger"]);
        bind(InputAction::SecondaryThrow, &["MouseRight", "KeyG", "GamepadLeftTrigger"]);
        bind(InputAction::Interact, &["KeyE", "GamepadWest"]);
        bind(InputAction::Flashlight, &["KeyF", "GamepadNorth"]);
        bind(InputAction::DropMarker, &["KeyQ", "GamepadDPadDown"]);
        bind(InputAction::Pause, &["Escape", "GamepadStart"]);
        bind(InputAction::QuickSave, &["F5"]);
        bind(InputAction::QuickLoad, &["F9"]);
        bind(InputAction::NextLevel, &["F6", "PageDown"]);
        bind(InputAction::PrevLevel, &["F7", "PageUp"]);
        bind(InputAction::HotReload, &["F8"]);
        bind(InputAction::MuteMusic, &["KeyM"]);

        Self {
            mouse_sensitivity: 0.0024,
            gamepad_look_speed: 2.35,
            gamepad_deadzone: 0.16,
            invert_y: false,
            bindings,
        }
    }
}

impl InputMap {
    pub fn load_or_default(path: &Path) -> Self {
        fs::read_to_string(path)
            .ok()
            .and_then(|s| toml::from_str::<Self>(&s).ok())
            .unwrap_or_default()
    }

    pub fn to_toml_string(&self) -> Result<String, String> {
        toml::to_string_pretty(self).map_err(|e| format!("controls TOML serialize error: {e}"))
    }

    /// True if any key/button name bound to `action` satisfies `pred`.
    pub fn matches(&self, action: InputAction, mut pred: impl FnMut(&str) -> bool) -> bool {
        self.bindings
            .get(&action)
            .is_some_and(|list| list.iter().any(|k| pred(k)))
    }
}

/// Sampled gamepad state merged into [`manifold_gameplay::PlayerInput`] each frame.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GamepadFrame {
    pub connected_count: usize,
    pub move_forward: f32,
    pub move_right: f32,
    pub look_yaw_rate: f32,
    pub look_pitch_rate: f32,
    pub sprint: bool,
    pub crouch: bool,
    pub jump_pressed: bool,
    pub fire_pressed: bool,
    pub throw_pressed: bool,
    pub interact_pressed: bool,
    pub flashlight_pressed: bool,
    pub pause_pressed: bool,
    pub menu_up: bool,
    pub menu_down: bool,
    pub menu_left: bool,
    pub menu_right: bool,
    pub menu_confirm: bool,
    pub menu_back: bool,
}

/// Safe live `gilrs` gamepad poller (gracefully becomes a no-op if no controller backend is present).
pub struct GamepadPoller {
    gilrs: Option<Gilrs>,
}

impl Default for GamepadPoller {
    fn default() -> Self {
        Self::new()
    }
}

impl GamepadPoller {
    pub fn new() -> Self {
        Self {
            gilrs: Gilrs::new().ok(),
        }
    }

    pub fn poll(&mut self, deadzone: f32) -> GamepadFrame {
        let mut out = GamepadFrame::default();
        let Some(gilrs) = &mut self.gilrs else {
            return out;
        };

        while let Some(ev) = gilrs.next_event() {
            if let EventType::ButtonPressed(btn, _) = ev.event {
                match btn {
                    Button::South => {
                        out.jump_pressed = true;
                        out.menu_confirm = true;
                    }
                    Button::East => {
                        out.menu_back = true;
                    }
                    Button::West => out.interact_pressed = true,
                    Button::North => out.flashlight_pressed = true,
                    Button::Start => out.pause_pressed = true,
                    Button::RightTrigger | Button::RightTrigger2 => out.fire_pressed = true,
                    Button::LeftTrigger | Button::LeftTrigger2 => out.throw_pressed = true,
                    Button::DPadUp => out.menu_up = true,
                    Button::DPadDown => out.menu_down = true,
                    Button::DPadLeft => out.menu_left = true,
                    Button::DPadRight => out.menu_right = true,
                    _ => {}
                }
            }
        }

        let dz = deadzone.clamp(0.05, 0.50);
        for (_, gp) in gilrs.gamepads() {
            if !gp.is_connected() {
                continue;
            }
            out.connected_count += 1;
            let lx = apply_deadzone(gp.value(Axis::LeftStickX), dz);
            let ly = apply_deadzone(gp.value(Axis::LeftStickY), dz);
            let rx = apply_deadzone(gp.value(Axis::RightStickX), dz);
            let ry = apply_deadzone(gp.value(Axis::RightStickY), dz);

            out.move_right = (out.move_right + lx).clamp(-1.0, 1.0);
            out.move_forward = (out.move_forward + ly).clamp(-1.0, 1.0);
            out.look_yaw_rate += rx;
            out.look_pitch_rate -= ry;

            if gp.is_pressed(Button::LeftThumb) {
                out.sprint = true;
            }
            if gp.is_pressed(Button::East) {
                out.crouch = true;
            }
        }
        out
    }
}

pub fn apply_deadzone(v: f32, deadzone: f32) -> f32 {
    if v.abs() < deadzone {
        0.0
    } else {
        let sign = v.signum();
        ((v.abs() - deadzone) / (1.0 - deadzone)).clamp(0.0, 1.0) * sign
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_input_map_roundtrips_toml_and_deadzone_filters_noise() {
        let map = InputMap::default();
        let raw = map.to_toml_string().expect("serialize controls.toml");
        let parsed: InputMap = toml::from_str(&raw).expect("parse controls.toml");
        assert_eq!(map, parsed);
        assert!(parsed.matches(InputAction::Jump, |k| k == "Space"));
        assert_eq!(apply_deadzone(0.10, 0.16), 0.0);
        assert!(apply_deadzone(0.80, 0.16) > 0.70);
    }
}
