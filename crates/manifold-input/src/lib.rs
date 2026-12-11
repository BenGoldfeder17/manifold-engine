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
//! One exception keeps older files working: when a file does not list `toggle_view` (added after
//! games wrote their files), its default names (`KeyV`, `GamepadRightThumb`) that the file binds
//! to another action are left out of `toggle_view`, with a warning naming both.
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
//!
//! Gamepads: every connected pad gets a stable slot (`0, 1, ...` in connection order; a slot
//! is freed when its pad disconnects and reused by the next pad). [`GamepadPoller::poll_pads`]
//! returns one [`GamepadFrame`] per slot plus all of them merged; single-player games use the
//! merged frame. Analog triggers count as held above `gamepad_trigger_threshold`.

#![forbid(unsafe_code)]

use gilrs::{Axis, Button, EventType, Gilrs};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashSet};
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
    /// Game-defined ability buttons, surfaced as `PlayerInput::abilities[0..16]` press edges.
    /// Unbound by default.
    #[serde(rename = "ability_1")]
    Ability1,
    #[serde(rename = "ability_2")]
    Ability2,
    #[serde(rename = "ability_3")]
    Ability3,
    #[serde(rename = "ability_4")]
    Ability4,
    #[serde(rename = "ability_5")]
    Ability5,
    #[serde(rename = "ability_6")]
    Ability6,
    #[serde(rename = "ability_7")]
    Ability7,
    #[serde(rename = "ability_8")]
    Ability8,
    #[serde(rename = "ability_9")]
    Ability9,
    #[serde(rename = "ability_10")]
    Ability10,
    #[serde(rename = "ability_11")]
    Ability11,
    #[serde(rename = "ability_12")]
    Ability12,
    #[serde(rename = "ability_13")]
    Ability13,
    #[serde(rename = "ability_14")]
    Ability14,
    #[serde(rename = "ability_15")]
    Ability15,
    #[serde(rename = "ability_16")]
    Ability16,
    /// Held aim (aim down sights, a scope, a charged throw), surfaced as
    /// `PlayerInput::aim_held`. Unbound by default because the right mouse button and the left
    /// trigger already throw props (`secondary_throw`).
    Aim,
    /// Reload the equipped weapon (`PlayerInput::reload`). `R` and the right bumper by default.
    Reload,
    /// Switch this player between first- and third-person view (`PlayerInput::toggle_view`).
    /// `V` and the right-stick click by default.
    ToggleView,
}

impl InputAction {
    pub const ALL: [Self; 38] = [
        Self::MoveForward,
        Self::MoveBackward,
        Self::MoveLeft,
        Self::MoveRight,
        Self::Jump,
        Self::Sprint,
        Self::Crouch,
        Self::PrimaryFire,
        Self::Reload,
        Self::Aim,
        Self::SecondaryThrow,
        Self::Interact,
        Self::Flashlight,
        Self::DropMarker,
        Self::ToggleView,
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
        Self::Ability5,
        Self::Ability6,
        Self::Ability7,
        Self::Ability8,
        Self::Ability9,
        Self::Ability10,
        Self::Ability11,
        Self::Ability12,
        Self::Ability13,
        Self::Ability14,
        Self::Ability15,
        Self::Ability16,
    ];

    /// The sixteen ability actions, in `PlayerInput::abilities` order.
    pub const ABILITIES: [Self; 16] = [
        Self::Ability1,
        Self::Ability2,
        Self::Ability3,
        Self::Ability4,
        Self::Ability5,
        Self::Ability6,
        Self::Ability7,
        Self::Ability8,
        Self::Ability9,
        Self::Ability10,
        Self::Ability11,
        Self::Ability12,
        Self::Ability13,
        Self::Ability14,
        Self::Ability15,
        Self::Ability16,
    ];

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
            Self::Ability5 => "ability_5",
            Self::Ability6 => "ability_6",
            Self::Ability7 => "ability_7",
            Self::Ability8 => "ability_8",
            Self::Ability9 => "ability_9",
            Self::Ability10 => "ability_10",
            Self::Ability11 => "ability_11",
            Self::Ability12 => "ability_12",
            Self::Ability13 => "ability_13",
            Self::Ability14 => "ability_14",
            Self::Ability15 => "ability_15",
            Self::Ability16 => "ability_16",
            Self::Aim => "aim",
            Self::Reload => "reload",
            Self::ToggleView => "toggle_view",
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
            Self::Ability5 => "Ability 5",
            Self::Ability6 => "Ability 6",
            Self::Ability7 => "Ability 7",
            Self::Ability8 => "Ability 8",
            Self::Ability9 => "Ability 9",
            Self::Ability10 => "Ability 10",
            Self::Ability11 => "Ability 11",
            Self::Ability12 => "Ability 12",
            Self::Ability13 => "Ability 13",
            Self::Ability14 => "Ability 14",
            Self::Ability15 => "Ability 15",
            Self::Ability16 => "Ability 16",
            Self::Aim => "Aim (hold)",
            Self::Reload => "Reload",
            Self::ToggleView => "Third-person view",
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
    /// How far (`0..1`) an analog trigger (`GamepadLeftTrigger`, `GamepadRightTrigger`) must be
    /// pulled to count as held; the press edge is the frame it crosses this value.
    pub gamepad_trigger_threshold: f32,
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
        bind(InputAction::ToggleView, &["KeyV", "GamepadRightThumb"]);
        bind(InputAction::Pause, &["Escape", "GamepadStart"]);
        bind(InputAction::QuickSave, &["F5"]);
        bind(InputAction::QuickLoad, &["F9"]);
        bind(InputAction::NextLevel, &["F6", "PageDown"]);
        bind(InputAction::PrevLevel, &["F7", "PageUp"]);
        bind(InputAction::HotReload, &["F8"]);
        bind(InputAction::MuteMusic, &["KeyM"]);
        bind(InputAction::Reload, &["KeyR", "GamepadRightBumper"]);
        bind(InputAction::Aim, &[]);
        for a in InputAction::ABILITIES {
            bind(a, &[]);
        }

        Self {
            mouse_sensitivity: 0.0024,
            gamepad_look_speed: 2.35,
            gamepad_deadzone: 0.16,
            gamepad_trigger_threshold: DEFAULT_TRIGGER_THRESHOLD,
            invert_y: false,
            bindings,
        }
    }
}

/// How far (`0..1`) an analog trigger must be pulled to count as held, unless `controls.toml`
/// sets `gamepad_trigger_threshold`.
pub const DEFAULT_TRIGGER_THRESHOLD: f32 = 0.5;

/// Actions added after games wrote their `controls.toml` files: when a file does not list one of
/// these, its default names that the file binds to another action are left out (with a
/// warning), so a game that already used `V` for an ability does not also switch views on it.
const GIVE_WAY: &[InputAction] = &[InputAction::ToggleView];

/// `controls.toml` as written by a user: every field optional, action names as plain strings
/// so unknown ones can be reported instead of failing the whole file.
#[derive(Deserialize)]
struct RawControls {
    mouse_sensitivity: Option<f32>,
    gamepad_look_speed: Option<f32>,
    gamepad_deadzone: Option<f32>,
    gamepad_trigger_threshold: Option<f32>,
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
        if let Some(v) = parsed.gamepad_trigger_threshold {
            if (0.05..=0.95).contains(&v) {
                map.gamepad_trigger_threshold = v;
            } else {
                warnings.push(format!(
                    "gamepad_trigger_threshold {v} is outside 0.05..0.95; using {DEFAULT_TRIGGER_THRESHOLD}"
                ));
            }
        }
        if let Some(v) = parsed.invert_y {
            map.invert_y = v;
        }
        for key in parsed.unknown.keys() {
            warnings.push(format!("unknown setting '{key}' ignored"));
        }
        let mut listed = BTreeSet::new();
        for (action_name, names) in parsed.bindings.unwrap_or_default() {
            let Some(action) = InputAction::from_config_name(&action_name) else {
                warnings.push(format!("unknown action '{action_name}' in [bindings] ignored"));
                continue;
            };
            listed.insert(action);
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
        // Defaults of actions added after games wrote their files give way to the file's own
        // use of those names.
        for &give in GIVE_WAY {
            if listed.contains(&give) {
                continue;
            }
            let defaults = map.bindings.get(&give).cloned().unwrap_or_default();
            let mut kept = Vec::with_capacity(defaults.len());
            for name in defaults {
                let other = listed
                    .iter()
                    .copied()
                    .find(|&a| a != give && map.bound_names(a).contains(&name));
                match other {
                    Some(other) => warnings.push(format!(
                        "default binding '{name}' of '{}' left out: this file binds it to '{}'",
                        give.config_name(),
                        other.config_name()
                    )),
                    None => kept.push(name),
                }
            }
            map.bindings.insert(give, kept);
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
    /// Left and right trigger axes, `0..1` (0 released). A pad that reports a trigger only as a
    /// button gives 0 or 1. Merged frames take the largest value over the pads.
    pub triggers: [f32; 2],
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

/// Every connected pad for one frame: `pads` holds `(slot, frame)` for each pad, by slot, and
/// `merged` is all of them together (sticks summed and clamped, buttons and menu edges combined,
/// trigger axes the largest).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GamepadSnapshot {
    pub merged: GamepadFrame,
    pub pads: Vec<(usize, GamepadFrame)>,
}

impl GamepadSnapshot {
    /// The frame of the pad in `slot`, if one is connected there.
    pub fn pad(&self, slot: usize) -> Option<&GamepadFrame> {
        self.pads.iter().find(|(s, _)| *s == slot).map(|(_, f)| f)
    }
}

/// One pad's raw state as read from the backend, before deadzones and thresholds. Bit `i` of
/// the masks is [`GAMEPAD_BUTTONS`]`[i]`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RawPadSample {
    pub left_stick: (f32, f32),
    pub right_stick: (f32, f32),
    /// Buttons the backend reports as down.
    pub buttons_down: u32,
    /// Analog values (`0..1`) of the left and right triggers; `None` when the pad reports them
    /// only as buttons.
    pub triggers: [Option<f32>; 2],
    /// Buttons with a press event since the previous poll (a tap shorter than a frame shows
    /// here even though it is no longer down).
    pub press_events: u32,
}

fn trigger_bits() -> [u32; 2] {
    [
        gamepad_bit("GamepadLeftTrigger").unwrap_or(0),
        gamepad_bit("GamepadRightTrigger").unwrap_or(0),
    ]
}

/// Turn one pad's raw sample into a [`GamepadFrame`]: radial stick deadzones, triggers held at
/// or above `trigger_threshold` (their press edge is the frame they cross it, or the frame the
/// backend reports a press event for a trigger that was not held in the previous frame, so a
/// pull and release between two polls still presses and one pull never presses twice), other
/// buttons as the backend reports them. The trigger axes are the analog values clamped to `0..1`
/// (0 for a value that is not finite), or 0/1 from the button for a pad without analog triggers.
/// `prev_held` is this pad's `held_mask` from the previous frame.
pub fn pad_frame(raw: &RawPadSample, prev_held: u32, deadzone: f32, trigger_threshold: f32) -> GamepadFrame {
    let dz = deadzone.clamp(0.05, 0.50);
    let (lx, ly) = apply_radial_deadzone(raw.left_stick.0, raw.left_stick.1, dz);
    let (rx, ry) = apply_radial_deadzone(raw.right_stick.0, raw.right_stick.1, dz);
    let trig = trigger_bits();
    let trig_all = trig[0] | trig[1];
    let mut held = raw.buttons_down & !trig_all;
    for (k, bit) in trig.iter().enumerate() {
        let down = match raw.triggers[k] {
            Some(v) => v >= trigger_threshold,
            None => raw.buttons_down & bit != 0,
        };
        if down {
            held |= bit;
        }
    }
    // A trigger presses when it crosses the threshold, or when the backend reports a press event
    // for it while it was not held in the previous frame (a pull and release between two polls).
    let pressed = (raw.press_events & !trig_all) | ((held | raw.press_events) & !prev_held & trig_all);
    let event = |name: &str| gamepad_bit(name).is_some_and(|b| raw.press_events & b != 0);
    let triggers = std::array::from_fn(|k| match raw.triggers[k] {
        Some(v) if v.is_finite() => v.clamp(0.0, 1.0),
        Some(_) => 0.0,
        None if raw.buttons_down & trig[k] != 0 => 1.0,
        None => 0.0,
    });
    GamepadFrame {
        connected_count: 1,
        move_forward: ly,
        move_right: lx,
        look_yaw_rate: rx,
        look_pitch_rate: -ry,
        pressed_mask: pressed,
        held_mask: held,
        triggers,
        menu_up: event("GamepadDPadUp"),
        menu_down: event("GamepadDPadDown"),
        menu_left: event("GamepadDPadLeft"),
        menu_right: event("GamepadDPadRight"),
        menu_confirm: event("GamepadSouth"),
        menu_back: event("GamepadEast"),
    }
}

/// All pads as one frame, the way a single-player game sees them (trigger axes: the largest
/// value over the pads).
pub fn merge_pad_frames(pads: &[(usize, GamepadFrame)]) -> GamepadFrame {
    let mut out = GamepadFrame::default();
    for (_, f) in pads {
        out.connected_count += 1;
        out.move_forward = (out.move_forward + f.move_forward).clamp(-1.0, 1.0);
        out.move_right = (out.move_right + f.move_right).clamp(-1.0, 1.0);
        out.look_yaw_rate += f.look_yaw_rate;
        out.look_pitch_rate += f.look_pitch_rate;
        out.pressed_mask |= f.pressed_mask;
        out.held_mask |= f.held_mask;
        for (o, v) in out.triggers.iter_mut().zip(f.triggers) {
            *o = o.max(v);
        }
        out.menu_up |= f.menu_up;
        out.menu_down |= f.menu_down;
        out.menu_left |= f.menu_left;
        out.menu_right |= f.menu_right;
        out.menu_confirm |= f.menu_confirm;
        out.menu_back |= f.menu_back;
    }
    out
}

/// Stable pad slots: a pad keeps its slot while connected; a disconnect frees the slot and the
/// next new pad takes the lowest free one.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PadSlots {
    slots: Vec<Option<usize>>,
}

impl PadSlots {
    /// Update with the backend ids connected now (in the backend's order) and return
    /// `(slot, id)` for each, by slot.
    pub fn update(&mut self, connected: &[usize]) -> Vec<(usize, usize)> {
        for s in &mut self.slots {
            if s.is_some_and(|id| !connected.contains(&id)) {
                *s = None;
            }
        }
        for &id in connected {
            if self.slots.contains(&Some(id)) {
                continue;
            }
            match self.slots.iter().position(Option::is_none) {
                Some(free) => self.slots[free] = Some(id),
                None => self.slots.push(Some(id)),
            }
        }
        self.slots
            .iter()
            .enumerate()
            .filter_map(|(slot, s)| s.map(|id| (slot, id)))
            .collect()
    }
}

/// Safe live `gilrs` gamepad poller (gracefully becomes a no-op if no controller backend is present).
pub struct GamepadPoller {
    gilrs: Option<Gilrs>,
    slots: PadSlots,
    /// `held_mask` of each slot in the previous poll (trigger press edges).
    prev_held: Vec<u32>,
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
            slots: PadSlots::default(),
            prev_held: Vec::new(),
        }
    }

    /// All connected pads merged into one frame, triggers at [`DEFAULT_TRIGGER_THRESHOLD`].
    /// See [`GamepadPoller::poll_pads`] for one frame per pad.
    pub fn poll(&mut self, deadzone: f32) -> GamepadFrame {
        self.poll_pads(deadzone, DEFAULT_TRIGGER_THRESHOLD).merged
    }

    /// One [`GamepadFrame`] per connected pad, by stable slot, plus the merged frame.
    pub fn poll_pads(&mut self, deadzone: f32, trigger_threshold: f32) -> GamepadSnapshot {
        let Some(gilrs) = &mut self.gilrs else {
            return GamepadSnapshot::default();
        };
        let mut events: Vec<(usize, u32)> = Vec::new();
        while let Some(ev) = gilrs.next_event() {
            if let EventType::ButtonPressed(btn, _) = ev.event
                && let Some(i) = GAMEPAD_BUTTONS.iter().position(|(_, b)| *b == btn)
            {
                let id: usize = ev.id.into();
                match events.iter_mut().find(|(e, _)| *e == id) {
                    Some(e) => e.1 |= 1 << i,
                    None => events.push((id, 1 << i)),
                }
            }
        }
        let mut raw: Vec<(usize, RawPadSample)> = Vec::new();
        for (gid, gp) in gilrs.gamepads() {
            if !gp.is_connected() {
                continue;
            }
            let id: usize = gid.into();
            let mut s = RawPadSample {
                left_stick: (gp.value(Axis::LeftStickX), gp.value(Axis::LeftStickY)),
                right_stick: (gp.value(Axis::RightStickX), gp.value(Axis::RightStickY)),
                triggers: [Button::LeftTrigger2, Button::RightTrigger2]
                    .map(|b| gp.button_data(b).map(|d| d.value())),
                press_events: events.iter().find(|(e, _)| *e == id).map_or(0, |e| e.1),
                ..RawPadSample::default()
            };
            for (i, (_, b)) in GAMEPAD_BUTTONS.iter().enumerate() {
                if gp.is_pressed(*b) {
                    s.buttons_down |= 1 << i;
                }
            }
            raw.push((id, s));
        }
        let ids: Vec<usize> = raw.iter().map(|r| r.0).collect();
        let slots = self.slots.update(&ids);
        let mut prev = vec![0u32; slots.iter().map(|(s, _)| s + 1).max().unwrap_or(0)];
        for (slot, _) in &slots {
            prev[*slot] = self.prev_held.get(*slot).copied().unwrap_or(0);
        }
        let mut snap = GamepadSnapshot::default();
        for (slot, id) in slots {
            let s = raw.iter().find(|r| r.0 == id).map(|r| r.1).unwrap_or_default();
            let f = pad_frame(&s, prev[slot], deadzone, trigger_threshold);
            prev[slot] = f.held_mask;
            snap.pads.push((slot, f));
        }
        self.prev_held = prev;
        snap.merged = merge_pad_frames(&snap.pads);
        snap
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

    fn bit(name: &str) -> u32 {
        gamepad_bit(name).unwrap()
    }

    #[test]
    fn reload_aim_and_sixteen_abilities_are_bindable() {
        let map = InputMap::default();
        assert_eq!(map.bound_names(InputAction::Reload), ["KeyR".to_string(), "GamepadRightBumper".to_string()]);
        assert!(map.bound_names(InputAction::Aim).is_empty(), "aim is unbound: right mouse throws props");
        assert_eq!(InputAction::ABILITIES.len(), 16);
        assert_eq!(InputAction::ABILITIES[15].config_name(), "ability_16");
        for a in InputAction::ALL {
            assert_eq!(InputAction::from_config_name(a.config_name()), Some(a));
        }
        let (map, warnings) = InputMap::parse_toml(
            "gamepad_trigger_threshold = 0.3\n[bindings]\naim = [\"MouseRight\", \"GamepadLeftTrigger\"]\nsecondary_throw = [\"KeyG\"]\nability_16 = [\"Digit0\"]\nreload = [\"KeyT\"]\n",
        )
        .unwrap();
        assert!(warnings.is_empty(), "{warnings:?}");
        assert_eq!(map.gamepad_trigger_threshold, 0.3);
        let mut st = InputState::new();
        st.press("MouseRight", true);
        st.press("Digit0", true);
        st.press("KeyT", true);
        assert!(st.action_held(&map, InputAction::Aim));
        assert!(!st.action_pressed(&map, InputAction::SecondaryThrow));
        assert!(st.action_pressed(&map, InputAction::Ability16));
        assert!(st.action_pressed(&map, InputAction::Reload));
        // The new keys survive a round trip through the serialized file.
        let again: InputMap = toml::from_str(&map.to_toml_string().unwrap()).unwrap();
        assert_eq!(again, map);
        // An absurd threshold is reported and ignored.
        let (map, warnings) = InputMap::parse_toml("gamepad_trigger_threshold = 1.5\n").unwrap();
        assert_eq!(map.gamepad_trigger_threshold, DEFAULT_TRIGGER_THRESHOLD);
        assert_eq!(warnings.len(), 1, "{warnings:?}");
    }

    #[test]
    fn analog_triggers_hold_above_the_threshold_and_press_once_per_pull() {
        let rt = bit("GamepadRightTrigger");
        let sample = |v: f32, events: u32| RawPadSample {
            triggers: [None, Some(v)],
            buttons_down: if v >= 0.75 { rt } else { 0 }, // the backend's own 0.75 threshold
            press_events: events,
            ..RawPadSample::default()
        };
        // Pulled to 0.6: held at the default 0.5 threshold although the backend says "up".
        let f1 = pad_frame(&sample(0.6, 0), 0, 0.16, 0.5);
        assert!(f1.held("GamepadRightTrigger") && f1.pressed("GamepadRightTrigger"));
        // Pulled further: the backend now fires its own press event; no second press edge.
        let f2 = pad_frame(&sample(0.9, rt), f1.held_mask, 0.16, 0.5);
        assert!(f2.held("GamepadRightTrigger") && !f2.pressed("GamepadRightTrigger"));
        // Below the threshold: released, even with a stale backend event.
        let f3 = pad_frame(&sample(0.3, rt), f2.held_mask, 0.16, 0.5);
        assert!(!f3.held("GamepadRightTrigger") && !f3.pressed("GamepadRightTrigger"));
        // A lighter threshold from controls.toml.
        let f4 = pad_frame(&sample(0.3, 0), f3.held_mask, 0.16, 0.25);
        assert!(f4.pressed("GamepadRightTrigger"));
        // A pull and release between two polls (a fast tap at a low frame rate): the trigger is
        // back at rest but the backend's press event arrived, so it is one press, not held.
        let f5 = pad_frame(&sample(0.0, rt), 0, 0.16, 0.5);
        assert!(f5.pressed("GamepadRightTrigger") && !f5.held("GamepadRightTrigger"));
        // The next poll without an event does not press again.
        let f6 = pad_frame(&sample(0.0, 0), f5.held_mask, 0.16, 0.5);
        assert!(!f6.pressed("GamepadRightTrigger"));
        // Two taps in two polls are two presses.
        let f7 = pad_frame(&sample(0.0, rt), f6.held_mask, 0.16, 0.5);
        assert!(f7.pressed("GamepadRightTrigger"));
        // A pull that crosses both thresholds in one poll presses in that poll only (the
        // backend's event during a pull already held does not press again: f2 above).
        let f8 = pad_frame(&sample(0.9, rt), 0, 0.16, 0.5);
        assert!(f8.pressed("GamepadRightTrigger") && f8.held("GamepadRightTrigger"));
        let f9 = pad_frame(&sample(0.9, 0), f8.held_mask, 0.16, 0.5);
        assert!(!f9.pressed("GamepadRightTrigger"));
        // A pad that reports the trigger only as a button keeps the backend's state.
        let digital = RawPadSample { buttons_down: rt, press_events: rt, ..RawPadSample::default() };
        assert!(pad_frame(&digital, 0, 0.16, 0.5).held("GamepadRightTrigger"));
        // A tap shorter than a frame on an ordinary button is still a press.
        let tap = RawPadSample { press_events: bit("GamepadSouth"), ..RawPadSample::default() };
        let f = pad_frame(&tap, 0, 0.16, 0.5);
        assert!(f.pressed("GamepadSouth") && !f.held("GamepadSouth") && f.menu_confirm);
    }

    #[test]
    fn pads_keep_their_slots_and_stay_separate_until_merged() {
        let mut slots = PadSlots::default();
        assert_eq!(slots.update(&[7, 3]), [(0, 7), (1, 3)]);
        assert_eq!(slots.update(&[3, 7]), [(0, 7), (1, 3)], "order of the backend list does not matter");
        assert_eq!(slots.update(&[3]), [(1, 3)], "pad 3 keeps slot 1 when pad 7 leaves");
        assert_eq!(slots.update(&[3, 9]), [(0, 9), (1, 3)], "a new pad takes the free slot");
        assert_eq!(slots.update(&[]), []);

        let a = pad_frame(
            &RawPadSample { left_stick: (0.0, 0.8), press_events: bit("GamepadSouth"), buttons_down: bit("GamepadSouth"), ..RawPadSample::default() },
            0,
            0.16,
            0.5,
        );
        let b = pad_frame(
            &RawPadSample { left_stick: (0.0, 0.9), triggers: [None, Some(1.0)], ..RawPadSample::default() },
            0,
            0.16,
            0.5,
        );
        let snap = GamepadSnapshot { merged: merge_pad_frames(&[(0, a), (1, b)]), pads: vec![(0, a), (1, b)] };
        assert!(snap.pad(0).unwrap().pressed("GamepadSouth") && !snap.pad(0).unwrap().held("GamepadRightTrigger"));
        assert!(snap.pad(1).unwrap().held("GamepadRightTrigger") && !snap.pad(1).unwrap().pressed("GamepadSouth"));
        assert!(snap.pad(2).is_none());
        let m = snap.merged;
        assert_eq!(m.connected_count, 2);
        assert!(m.pressed("GamepadSouth") && m.held("GamepadRightTrigger") && m.menu_confirm);
        assert_eq!(m.move_forward, 1.0, "sticks are summed and clamped");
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
