//! # Manifold Input (`manifold-input`)
//!
//! Remappable semantic action bindings (`assets/config/controls.toml`) and live cross-platform
//! gamepad polling (Xbox, DualSense, Switch Pro, Steam Deck via `gilrs`) with radial deadzones:
//! - [`InputAction`] & [`InputMap`]: Declarative TOML-serializable bindings mapping semantic
//!   gameplay & menu actions to key, mouse-button and controller-button names.
//! - [`InputState`]: which bound names are held and which were pressed since the last frame,
//!   resolved through an [`InputMap`] into held and pressed actions.
//! - [`GamepadPoller`]: Zero-panic live controller state sampler safe on headless CI hosts.
//!
//! ## `controls.toml`
//!
//! Every field is optional; anything missing keeps its default. A `[bindings]` table replaces
//! only the actions it lists (`action = ["Name", ...]`, an empty list unbinds the action), so a
//! file containing just `jump = ["KeyJ"]` rebinds jump and leaves everything else alone.
//! Unknown action names, unknown binding names and unknown top-level keys are reported as
//! warnings (on stderr by [`InputMap::load_or_default`]) and ignored; a file that is not valid
//! TOML is reported and the defaults are used.
//!
//! Binding names:
//! - Keyboard: winit `KeyCode` names (`KeyW`, `Digit1`, `Space`, `ShiftLeft`, `F5`, `ArrowUp`,
//!   `Numpad0`, `Backquote`, ...).
//! - Mouse: `MouseLeft`, `MouseRight`, `MouseMiddle`, `MouseBack`, `MouseForward`.
//! - Gamepad: see [`GAMEPAD_BUTTONS`] (`GamepadSouth` = A / Cross, `GamepadRightTrigger` = RT,
//!   `GamepadRightBumper` = RB, `GamepadDPadDown`, ...).
//!
//! Any action can be bound to any of these. Menu navigation (arrows / WASD / Enter / Space /
//! Backspace, D-pad / South / East), `Tab` (codex), `F1`-`F4` and `F11` are fixed.

#![forbid(unsafe_code)]

use gilrs::{Axis, Button, EventType, Gilrs};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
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
    /// Game-defined ability buttons, surfaced as `PlayerInput::abilities[0..4]` press edges.
    /// Unbound by default.
    #[serde(rename = "ability_1")]
    Ability1,
    #[serde(rename = "ability_2")]
    Ability2,
    #[serde(rename = "ability_3")]
    Ability3,
    #[serde(rename = "ability_4")]
    Ability4,
}

impl InputAction {
    pub const ALL: [Self; 23] = [
        Self::MoveForward,
        Self::MoveBackward,
        Self::MoveLeft,
        Self::MoveRight,
        Self::Jump,
        Self::Sprint,
        Self::Crouch,
        Self::PrimaryFire,
        Self::SecondaryThrow,
        Self::Interact,
        Self::Flashlight,
        Self::DropMarker,
        Self::Pause,
        Self::QuickSave,
        Self::QuickLoad,
        Self::NextLevel,
        Self::PrevLevel,
        Self::HotReload,
        Self::MuteMusic,
        Self::Ability1,
        Self::Ability2,
        Self::Ability3,
        Self::Ability4,
    ];

    /// The four ability actions, in `PlayerInput::abilities` order.
    pub const ABILITIES: [Self; 4] = [Self::Ability1, Self::Ability2, Self::Ability3, Self::Ability4];

    /// The name used for this action in `controls.toml`.
    pub fn config_name(self) -> &'static str {
        match self {
            Self::MoveForward => "move_forward",
            Self::MoveBackward => "move_backward",
            Self::MoveLeft => "move_left",
            Self::MoveRight => "move_right",
            Self::Jump => "jump",
            Self::Sprint => "sprint",
            Self::Crouch => "crouch",
            Self::PrimaryFire => "primary_fire",
            Self::SecondaryThrow => "secondary_throw",
            Self::Interact => "interact",
            Self::Flashlight => "flashlight",
            Self::DropMarker => "drop_marker",
            Self::Pause => "pause",
            Self::QuickSave => "quick_save",
            Self::QuickLoad => "quick_load",
            Self::NextLevel => "next_level",
            Self::PrevLevel => "prev_level",
            Self::HotReload => "hot_reload",
            Self::MuteMusic => "mute_music",
            Self::Ability1 => "ability_1",
            Self::Ability2 => "ability_2",
            Self::Ability3 => "ability_3",
            Self::Ability4 => "ability_4",
        }
    }

    /// Look up an action by its `controls.toml` name.
    pub fn from_config_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|a| a.config_name() == name)
    }

    /// Short human-readable description for the Controls screen.
    pub fn label(self) -> &'static str {
        match self {
            Self::MoveForward => "Move forward",
            Self::MoveBackward => "Move back",
            Self::MoveLeft => "Strafe left",
            Self::MoveRight => "Strafe right",
            Self::Jump => "Jump",
            Self::Sprint => "Sprint",
            Self::Crouch => "Crouch / slide",
            Self::PrimaryFire => "Fire",
            Self::SecondaryThrow => "Throw prop",
            Self::Interact => "Interact / talk",
            Self::Flashlight => "Flashlight",
            Self::DropMarker => "Drop marker",
            Self::Pause => "Pause menu",
            Self::QuickSave => "Save checkpoint",
            Self::QuickLoad => "Restore checkpoint",
            Self::NextLevel => "Next level",
            Self::PrevLevel => "Previous level",
            Self::HotReload => "Hot-reload level",
            Self::MuteMusic => "Mute music",
            Self::Ability1 => "Ability 1",
            Self::Ability2 => "Ability 2",
            Self::Ability3 => "Ability 3",
            Self::Ability4 => "Ability 4",
        }
    }
}

/// Mouse button binding names.
pub const MOUSE_BUTTONS: [&str; 5] = [
    "MouseLeft",
    "MouseRight",
    "MouseMiddle",
    "MouseBack",
    "MouseForward",
];

/// Gamepad button binding names and the `gilrs` buttons they stand for. Bit `i` of
/// [`GamepadFrame::pressed_mask`] / [`GamepadFrame::held_mask`] is entry `i`.
pub const GAMEPAD_BUTTONS: [(&str, Button); 17] = [
    ("GamepadSouth", Button::South),
    ("GamepadEast", Button::East),
    ("GamepadWest", Button::West),
    ("GamepadNorth", Button::North),
    ("GamepadLeftBumper", Button::LeftTrigger),
    ("GamepadRightBumper", Button::RightTrigger),
    ("GamepadLeftTrigger", Button::LeftTrigger2),
    ("GamepadRightTrigger", Button::RightTrigger2),
    ("GamepadSelect", Button::Select),
    ("GamepadStart", Button::Start),
    ("GamepadMode", Button::Mode),
    ("GamepadLeftThumb", Button::LeftThumb),
    ("GamepadRightThumb", Button::RightThumb),
    ("GamepadDPadUp", Button::DPadUp),
    ("GamepadDPadDown", Button::DPadDown),
    ("GamepadDPadLeft", Button::DPadLeft),
    ("GamepadDPadRight", Button::DPadRight),
];

fn gamepad_bit(name: &str) -> Option<u32> {
    GAMEPAD_BUTTONS
        .iter()
        .position(|(n, _)| *n == name)
        .map(|i| 1u32 << i)
}

const NAMED_KEYS: &[&str] = &[
    "Space", "Enter", "Escape", "Tab", "Backspace", "ShiftLeft", "ShiftRight", "ControlLeft",
    "ControlRight", "AltLeft", "AltRight", "SuperLeft", "SuperRight", "ArrowUp", "ArrowDown",
    "ArrowLeft", "ArrowRight", "PageUp", "PageDown", "Home", "End", "Insert", "Delete",
    "CapsLock", "Backquote", "Minus", "Equal", "BracketLeft", "BracketRight", "Backslash",
    "Semicolon", "Quote", "Comma", "Period", "Slash", "IntlBackslash", "NumpadAdd",
    "NumpadSubtract", "NumpadMultiply", "NumpadDivide", "NumpadDecimal", "NumpadEnter",
    "NumpadEqual", "NumpadComma", "NumLock", "ScrollLock", "PrintScreen", "Pause", "ContextMenu",
];

/// True if `name` is a binding name this crate understands (keyboard, mouse or gamepad).
pub fn is_known_binding_name(name: &str) -> bool {
    if NAMED_KEYS.contains(&name) || MOUSE_BUTTONS.contains(&name) || gamepad_bit(name).is_some() {
        return true;
    }
    let one_char = |rest: &str, ok: fn(char) -> bool| {
        let mut c = rest.chars();
        matches!((c.next(), c.next()), (Some(ch), None) if ok(ch))
    };
    if let Some(rest) = name.strip_prefix("Key") {
        return one_char(rest, |c| c.is_ascii_uppercase());
    }
    if let Some(rest) = name.strip_prefix("Digit") {
        return one_char(rest, |c| c.is_ascii_digit());
    }
    if let Some(rest) = name.strip_prefix("Numpad") {
        return one_char(rest, |c| c.is_ascii_digit());
    }
    if let Some(rest) = name.strip_prefix('F') {
        return rest.parse::<u8>().is_ok_and(|n| (1..=24).contains(&n));
    }
    false
}

/// Short on-screen name for a binding (`KeyW` -> `W`, `MouseLeft` -> `LMB`,
/// `GamepadSouth` -> `Pad A`).
pub fn display_name(name: &str) -> String {
    let fixed = match name {
        "MouseLeft" => "LMB",
        "MouseRight" => "RMB",
        "MouseMiddle" => "MMB",
        "MouseBack" => "Mouse4",
        "MouseForward" => "Mouse5",
        "GamepadSouth" => "Pad A",
        "GamepadEast" => "Pad B",
        "GamepadWest" => "Pad X",
        "GamepadNorth" => "Pad Y",
        "GamepadLeftBumper" => "Pad LB",
        "GamepadRightBumper" => "Pad RB",
        "GamepadLeftTrigger" => "Pad LT",
        "GamepadRightTrigger" => "Pad RT",
        "GamepadLeftThumb" => "Pad L3",
        "GamepadRightThumb" => "Pad R3",
        "GamepadStart" => "Pad Start",
        "GamepadSelect" => "Pad Select",
        "GamepadMode" => "Pad Home",
        "ShiftLeft" => "LShift",
        "ShiftRight" => "RShift",
        "ControlLeft" => "LCtrl",
        "ControlRight" => "RCtrl",
        "AltLeft" => "LAlt",
        "AltRight" => "RAlt",
        "Escape" => "Esc",
        "PageUp" => "PgUp",
        "PageDown" => "PgDn",
        _ => "",
    };
    if !fixed.is_empty() {
        return fixed.to_string();
    }
    for prefix in ["Key", "Digit", "Arrow", "GamepadDPad"] {
        if let Some(rest) = name.strip_prefix(prefix)
            && !rest.is_empty()
        {
            return if prefix == "GamepadDPad" {
                format!("Pad {rest}")
            } else {
                rest.to_string()
            };
        }
    }
    name.to_string()
}

/// Declarative remappable control configuration stored in `assets/config/controls.toml`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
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
        bind(InputAction::Crouch, &["ControlLeft", "ControlRight", "KeyC", "GamepadEast"]);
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
        for a in InputAction::ABILITIES {
            bind(a, &[]);
        }

        Self {
            mouse_sensitivity: 0.0024,
            gamepad_look_speed: 2.35,
            gamepad_deadzone: 0.16,
            invert_y: false,
            bindings,
        }
    }
}

/// `controls.toml` as written by a user: every field optional, action names as plain strings
/// so unknown ones can be reported instead of failing the whole file.
#[derive(Deserialize)]
struct RawControls {
    mouse_sensitivity: Option<f32>,
    gamepad_look_speed: Option<f32>,
    gamepad_deadzone: Option<f32>,
    invert_y: Option<bool>,
    bindings: Option<BTreeMap<String, Vec<String>>>,
    #[serde(flatten)]
    unknown: BTreeMap<String, toml::Value>,
}

impl InputMap {
    /// Load `path` over the defaults. A missing file silently gives the defaults; a file that
    /// cannot be parsed, and unknown actions, binding names or keys inside it, are reported on
    /// stderr.
    pub fn load_or_default(path: &Path) -> Self {
        let Ok(raw) = fs::read_to_string(path) else {
            return Self::default();
        };
        match Self::parse_toml(&raw) {
            Ok((map, warnings)) => {
                for w in warnings {
                    eprintln!("manifold-input: {}: {w}", path.display());
                }
                map
            }
            Err(e) => {
                eprintln!(
                    "manifold-input: {} could not be read, using default controls: {e}",
                    path.display()
                );
                Self::default()
            }
        }
    }

    /// Parse a `controls.toml` document over the defaults (see the crate docs for the rules).
    /// Returns the map and a list of warnings about entries that were ignored; `Err` only when
    /// the text is not valid TOML of the expected shape.
    pub fn parse_toml(raw: &str) -> Result<(Self, Vec<String>), String> {
        let parsed: RawControls = toml::from_str(raw).map_err(|e| e.to_string())?;
        let mut map = Self::default();
        let mut warnings = Vec::new();
        if let Some(v) = parsed.mouse_sensitivity {
            map.mouse_sensitivity = v;
        }
        if let Some(v) = parsed.gamepad_look_speed {
            map.gamepad_look_speed = v;
        }
        if let Some(v) = parsed.gamepad_deadzone {
            map.gamepad_deadzone = v;
        }
        if let Some(v) = parsed.invert_y {
            map.invert_y = v;
        }
        for key in parsed.unknown.keys() {
            warnings.push(format!("unknown setting '{key}' ignored"));
        }
        for (action_name, names) in parsed.bindings.unwrap_or_default() {
            let Some(action) = InputAction::from_config_name(&action_name) else {
                warnings.push(format!("unknown action '{action_name}' in [bindings] ignored"));
                continue;
            };
            let mut kept = Vec::with_capacity(names.len());
            for n in names {
                if is_known_binding_name(&n) {
                    kept.push(n);
                } else {
                    warnings.push(format!(
                        "unknown key or button name '{n}' for '{action_name}' ignored"
                    ));
                }
            }
            map.bindings.insert(action, kept);
        }
        Ok((map, warnings))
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

    /// The names bound to `action` (empty if unbound).
    pub fn bound_names(&self, action: InputAction) -> &[String] {
        self.bindings.get(&action).map(Vec::as_slice).unwrap_or(&[])
    }

    /// `(keys, action)` rows for a controls screen: every bound action with its bindings'
    /// display names, then the fixed keys. Unbound actions are left out.
    pub fn control_rows(&self) -> Vec<(String, String)> {
        let mut rows: Vec<(String, String)> = InputAction::ALL
            .iter()
            .filter_map(|&a| {
                let names = self.bound_names(a);
                (!names.is_empty()).then(|| {
                    let keys: Vec<String> = names.iter().map(|n| display_name(n)).collect();
                    (keys.join(" / "), a.label().to_string())
                })
            })
            .collect();
        for (k, d) in [
            ("Tab", "Quest journal & codex"),
            ("1-4", "Dialogue choice"),
            ("F1 / F2", "Debug view / RT quality"),
            ("F3 / F4", "Upscaler / quality preset"),
            ("F11", "Fullscreen"),
        ] {
            rows.push((k.to_string(), d.to_string()));
        }
        rows
    }
}

/// Which binding names are held and which were pressed since the last
/// [`InputState::end_frame`], from keyboard, mouse and gamepad together.
#[derive(Clone, Debug, Default)]
pub struct InputState {
    held: HashSet<String>,
    pressed: HashSet<String>,
    gamepad_held: u32,
    gamepad_pressed: u32,
}

impl InputState {
    pub fn new() -> Self {
        Self::default()
    }

    /// A key or mouse button went down. `edge` is false when the press was used by a menu,
    /// the cursor capture or a hotkey, so gameplay must not also see it as a press.
    pub fn press(&mut self, name: &str, edge: bool) {
        self.held.insert(name.to_string());
        if edge {
            self.pressed.insert(name.to_string());
        }
    }

    pub fn release(&mut self, name: &str) {
        self.held.remove(name);
    }

    /// Take this frame's gamepad sample. `edges` false drops its button presses (they were
    /// used for menu or dialogue navigation) while keeping held buttons.
    pub fn set_gamepad(&mut self, frame: &GamepadFrame, edges: bool) {
        self.gamepad_held = frame.held_mask;
        self.gamepad_pressed |= if edges { frame.pressed_mask } else { 0 };
    }

    /// Forget everything held or pressed (window focus lost).
    pub fn clear(&mut self) {
        self.held.clear();
        self.pressed.clear();
        self.gamepad_held = 0;
        self.gamepad_pressed = 0;
    }

    /// Drop press edges; call after the frame's input has been built.
    pub fn end_frame(&mut self) {
        self.pressed.clear();
        self.gamepad_pressed = 0;
    }

    pub fn is_down(&self, name: &str) -> bool {
        self.held.contains(name) || gamepad_bit(name).is_some_and(|b| self.gamepad_held & b != 0)
    }

    pub fn was_pressed(&self, name: &str) -> bool {
        self.pressed.contains(name)
            || gamepad_bit(name).is_some_and(|b| self.gamepad_pressed & b != 0)
    }

    pub fn action_held(&self, map: &InputMap, action: InputAction) -> bool {
        map.matches(action, |n| self.is_down(n))
    }

    pub fn action_pressed(&self, map: &InputMap, action: InputAction) -> bool {
        map.matches(action, |n| self.was_pressed(n))
    }
}

/// Sampled gamepad state for one frame.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GamepadFrame {
    pub connected_count: usize,
    pub move_forward: f32,
    pub move_right: f32,
    pub look_yaw_rate: f32,
    pub look_pitch_rate: f32,
    /// Buttons pressed since the previous poll (bit `i` = [`GAMEPAD_BUTTONS`]`[i]`).
    pub pressed_mask: u32,
    /// Buttons currently held on any connected pad.
    pub held_mask: u32,
    /// Fixed menu navigation edges: D-pad, South (confirm), East (back).
    pub menu_up: bool,
    pub menu_down: bool,
    pub menu_left: bool,
    pub menu_right: bool,
    pub menu_confirm: bool,
    pub menu_back: bool,
}

impl GamepadFrame {
    pub fn pressed(&self, name: &str) -> bool {
        gamepad_bit(name).is_some_and(|b| self.pressed_mask & b != 0)
    }

    pub fn held(&self, name: &str) -> bool {
        gamepad_bit(name).is_some_and(|b| self.held_mask & b != 0)
    }

    /// True if any menu navigation edge is set.
    pub fn any_menu_nav(&self) -> bool {
        self.menu_up
            || self.menu_down
            || self.menu_left
            || self.menu_right
            || self.menu_confirm
            || self.menu_back
    }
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
                if let Some(i) = GAMEPAD_BUTTONS.iter().position(|(_, b)| *b == btn) {
                    out.pressed_mask |= 1 << i;
                }
                match btn {
                    Button::South => out.menu_confirm = true,
                    Button::East => out.menu_back = true,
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
            let (lx, ly) =
                apply_radial_deadzone(gp.value(Axis::LeftStickX), gp.value(Axis::LeftStickY), dz);
            let (rx, ry) =
                apply_radial_deadzone(gp.value(Axis::RightStickX), gp.value(Axis::RightStickY), dz);

            out.move_right = (out.move_right + lx).clamp(-1.0, 1.0);
            out.move_forward = (out.move_forward + ly).clamp(-1.0, 1.0);
            out.look_yaw_rate += rx;
            out.look_pitch_rate -= ry;

            for (i, (_, b)) in GAMEPAD_BUTTONS.iter().enumerate() {
                if gp.is_pressed(*b) {
                    out.held_mask |= 1 << i;
                }
            }
        }
        out
    }
}

/// One-axis deadzone with rescaling (kept for callers that filter a single axis).
pub fn apply_deadzone(v: f32, deadzone: f32) -> f32 {
    if v.abs() < deadzone {
        0.0
    } else {
        let sign = v.signum();
        ((v.abs() - deadzone) / (1.0 - deadzone)).clamp(0.0, 1.0) * sign
    }
}

/// Radial stick deadzone: the stick vector is zero inside a circle of radius `deadzone` and
/// rescaled so the output magnitude runs from 0 at the circle's edge to 1 at full tilt, keeping
/// the stick's direction (no snapping to the axes on diagonals).
pub fn apply_radial_deadzone(x: f32, y: f32, deadzone: f32) -> (f32, f32) {
    let mag = x.hypot(y);
    if mag < deadzone || mag <= f32::EPSILON {
        return (0.0, 0.0);
    }
    let scaled = ((mag - deadzone) / (1.0 - deadzone)).clamp(0.0, 1.0);
    (x / mag * scaled, y / mag * scaled)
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
        let (re_parsed, warnings) = InputMap::parse_toml(&raw).expect("parse_toml");
        assert_eq!(re_parsed, map);
        assert!(warnings.is_empty(), "{warnings:?}");
    }

    #[test]
    fn every_default_binding_name_is_known() {
        for (action, names) in &InputMap::default().bindings {
            for n in names {
                assert!(is_known_binding_name(n), "{action:?} -> {n}");
            }
        }
        for n in ["KeyZ", "Digit0", "F12", "F24", "Numpad5", "MouseMiddle", "GamepadRightBumper"] {
            assert!(is_known_binding_name(n), "{n}");
        }
        for n in ["Keyw", "KeyAB", "F0", "F25", "Mouse4", "GamepadA", ""] {
            assert!(!is_known_binding_name(n), "{n}");
        }
    }

    #[test]
    fn partial_controls_file_merges_over_defaults() {
        // Only one binding and no scalar settings: everything else keeps its default.
        let (map, warnings) = InputMap::parse_toml("[bindings]\njump = [\"KeyJ\"]\n").unwrap();
        assert!(warnings.is_empty(), "{warnings:?}");
        assert_eq!(map.bound_names(InputAction::Jump), ["KeyJ".to_string()]);
        let defaults = InputMap::default();
        assert_eq!(map.bound_names(InputAction::Pause), defaults.bound_names(InputAction::Pause));
        assert_eq!(
            map.bound_names(InputAction::MoveForward),
            defaults.bound_names(InputAction::MoveForward)
        );
        assert_eq!(map.mouse_sensitivity, defaults.mouse_sensitivity);

        // Scalars only, no [bindings] table.
        let (map, _) = InputMap::parse_toml("invert_y = true\n").unwrap();
        assert!(map.invert_y);
        assert_eq!(map.bindings, defaults.bindings);

        // An empty list unbinds an action.
        let (map, _) = InputMap::parse_toml("[bindings]\ndrop_marker = []\n").unwrap();
        assert!(map.bound_names(InputAction::DropMarker).is_empty());
    }

    #[test]
    fn unknown_names_are_reported_not_fatal() {
        let src = "mouse_sensitivity = 0.003\nturbo = true\n[bindings]\nfire = [\"MouseLeft\"]\njump = [\"Space\", \"Spacebar\"]\n";
        let (map, warnings) = InputMap::parse_toml(src).unwrap();
        assert_eq!(map.mouse_sensitivity, 0.003);
        assert_eq!(map.bound_names(InputAction::Jump), ["Space".to_string()]);
        assert_eq!(warnings.len(), 3, "{warnings:?}");
        assert!(warnings.iter().any(|w| w.contains("'turbo'")));
        assert!(warnings.iter().any(|w| w.contains("'fire'")));
        assert!(warnings.iter().any(|w| w.contains("'Spacebar'")));
        assert!(InputMap::parse_toml("[bindings\n").is_err());
    }

    #[test]
    fn abilities_and_mouse_buttons_bind_like_any_key() {
        let src = "[bindings]\nability_1 = [\"MouseMiddle\", \"Digit1\"]\nability_4 = [\"GamepadRightBumper\"]\njump = [\"MouseBack\"]\nprimary_fire = [\"MouseForward\", \"KeyX\"]\n";
        let (map, warnings) = InputMap::parse_toml(src).unwrap();
        assert!(warnings.is_empty(), "{warnings:?}");
        // Abilities are unbound by default.
        assert!(InputMap::default().bound_names(InputAction::Ability2).is_empty());

        let mut st = InputState::new();
        st.press("MouseMiddle", true);
        st.press("MouseBack", true);
        assert!(st.action_pressed(&map, InputAction::Ability1));
        assert!(st.action_pressed(&map, InputAction::Jump));
        assert!(!st.action_pressed(&map, InputAction::Ability2));

        // Press edges last one frame; held state lasts until release.
        st.press("KeyX", true);
        assert!(st.action_held(&map, InputAction::PrimaryFire));
        st.end_frame();
        assert!(!st.action_pressed(&map, InputAction::Ability1));
        assert!(st.action_held(&map, InputAction::PrimaryFire));
        st.release("KeyX");
        assert!(!st.action_held(&map, InputAction::PrimaryFire));

        // A press used by a menu holds the key but is not an edge.
        st.press("Digit1", false);
        assert!(!st.action_pressed(&map, InputAction::Ability1));

        // Gamepad buttons resolve through the same map.
        let bit = |n: &str| 1u32 << GAMEPAD_BUTTONS.iter().position(|(b, _)| *b == n).unwrap();
        let frame = GamepadFrame {
            pressed_mask: bit("GamepadRightBumper"),
            held_mask: bit("GamepadRightBumper"),
            ..GamepadFrame::default()
        };
        st.set_gamepad(&frame, true);
        assert!(st.action_pressed(&map, InputAction::Ability4));
        st.end_frame();
        st.set_gamepad(&frame, false);
        assert!(!st.action_pressed(&map, InputAction::Ability4));

        st.clear();
        assert!(!st.is_down("MouseMiddle"));
    }

    #[test]
    fn shipped_controls_toml_parses_without_warnings() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/config/controls.toml");
        let Ok(raw) = fs::read_to_string(&path) else {
            return; // assets not baked in this checkout
        };
        let (map, warnings) = InputMap::parse_toml(&raw).expect("shipped controls.toml parses");
        assert!(warnings.is_empty(), "{warnings:?}");
        assert!(map.matches(InputAction::Pause, |k| k == "Escape"));
    }

    #[test]
    fn control_rows_follow_the_loaded_map() {
        let (map, _) = InputMap::parse_toml("[bindings]\njump = [\"KeyJ\", \"GamepadSouth\"]\nability_2 = [\"MouseMiddle\"]\n").unwrap();
        let rows = map.control_rows();
        assert!(rows.contains(&("J / Pad A".to_string(), "Jump".to_string())), "{rows:?}");
        assert!(rows.contains(&("MMB".to_string(), "Ability 2".to_string())));
        assert!(!rows.iter().any(|(_, a)| a == "Ability 1"), "unbound actions are left out");
        assert_eq!(display_name("ArrowUp"), "Up");
        assert_eq!(display_name("GamepadDPadDown"), "Pad Down");
        assert_eq!(display_name("F5"), "F5");
    }

    #[test]
    fn radial_deadzone_keeps_direction() {
        assert_eq!(apply_radial_deadzone(0.1, 0.1, 0.16), (0.0, 0.0));
        let (x, y) = apply_radial_deadzone(0.7, 0.7, 0.16);
        assert!((x - y).abs() < 1e-6, "diagonal stays diagonal");
        let (x, y) = apply_radial_deadzone(1.0, 0.0, 0.16);
        assert!((x - 1.0).abs() < 1e-6 && y == 0.0);
        // A diagonal just outside the circle is not zeroed even though each axis is below it.
        let (x, _) = apply_radial_deadzone(0.13, 0.13, 0.16);
        assert!(x > 0.0);
    }
}
