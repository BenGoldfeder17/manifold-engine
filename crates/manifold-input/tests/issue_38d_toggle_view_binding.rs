//! The `toggle_view` action (issue #38): bound to `V` and the right-stick click by default, and
//! a default that gives way to a `controls.toml` which uses either name for another action.

use manifold_input::{InputAction, InputMap};

fn names(v: &[&str]) -> Vec<String> {
    v.iter().map(|s| (*s).to_string()).collect()
}

#[test]
fn toggle_view_has_v_and_r3_by_default() {
    let map = InputMap::default();
    assert_eq!(map.bound_names(InputAction::ToggleView), names(&["KeyV", "GamepadRightThumb"]));
    assert_eq!(InputAction::from_config_name("toggle_view"), Some(InputAction::ToggleView));
    assert_eq!(InputAction::ToggleView.config_name(), "toggle_view");
    assert_eq!(InputAction::ToggleView.label(), "Third-person view");
    assert!(InputAction::ALL.contains(&InputAction::ToggleView));
    // Right after `DropMarker` on the Controls screen.
    let at = InputAction::ALL.iter().position(|&a| a == InputAction::ToggleView).unwrap();
    assert_eq!(InputAction::ALL[at - 1], InputAction::DropMarker);
    let rows = map.control_rows();
    assert!(
        rows.contains(&("V / Pad R3".to_string(), "Third-person view".to_string())),
        "{rows:?}"
    );
    // No other default action uses either name.
    for a in InputAction::ALL {
        if a != InputAction::ToggleView {
            for n in map.bound_names(a) {
                assert!(n != "KeyV" && n != "GamepadRightThumb", "{a:?} also has {n}");
            }
        }
    }
}

#[test]
fn a_file_that_uses_v_elsewhere_keeps_it() {
    let (map, warnings) = InputMap::parse_toml("[bindings]\nability_1 = [\"KeyV\"]\n").unwrap();
    assert_eq!(map.bound_names(InputAction::Ability1), names(&["KeyV"]));
    assert_eq!(map.bound_names(InputAction::ToggleView), names(&["GamepadRightThumb"]));
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert!(warnings[0].contains("toggle_view") && warnings[0].contains("ability_1"), "{warnings:?}");
    assert!(warnings[0].contains("KeyV"), "{warnings:?}");

    // Both names used elsewhere: toggle_view is left unbound, one warning per name.
    let (map, warnings) =
        InputMap::parse_toml("[bindings]\nability_1 = [\"KeyV\"]\nsprint = [\"GamepadRightThumb\"]\n").unwrap();
    assert!(map.bound_names(InputAction::ToggleView).is_empty());
    assert_eq!(map.bound_names(InputAction::Sprint), names(&["GamepadRightThumb"]));
    assert_eq!(warnings.len(), 2, "{warnings:?}");
    assert!(warnings.iter().any(|w| w.contains("GamepadRightThumb") && w.contains("sprint")), "{warnings:?}");
}

#[test]
fn a_file_that_binds_toggle_view_is_obeyed() {
    let (map, warnings) =
        InputMap::parse_toml("[bindings]\ntoggle_view = [\"KeyT\"]\nability_1 = [\"KeyV\"]\n").unwrap();
    assert_eq!(map.bound_names(InputAction::ToggleView), names(&["KeyT"]));
    assert_eq!(map.bound_names(InputAction::Ability1), names(&["KeyV"]));
    assert!(warnings.is_empty(), "{warnings:?}");

    // Written as given, also when it shares a name with another action.
    let (map, warnings) =
        InputMap::parse_toml("[bindings]\ntoggle_view = [\"KeyV\"]\nability_1 = [\"KeyV\"]\n").unwrap();
    assert_eq!(map.bound_names(InputAction::ToggleView), names(&["KeyV"]));
    assert!(warnings.is_empty(), "{warnings:?}");
}

/// `default_controls_toml` as shipped before `toggle_view` existed.
const OLD_STOCK_CONTROLS: &str = r#"mouse_sensitivity = 0.0024
gamepad_look_speed = 2.35
gamepad_deadzone = 0.16
invert_y = false

[bindings]
move_forward = ["KeyW", "ArrowUp"]
move_backward = ["KeyS", "ArrowDown"]
move_left = ["KeyA", "ArrowLeft"]
move_right = ["KeyD", "ArrowRight"]
jump = ["Space", "GamepadSouth"]
sprint = ["ShiftLeft", "ShiftRight", "GamepadLeftThumb"]
crouch = ["ControlLeft", "ControlRight", "KeyC", "GamepadEast"]
primary_fire = ["MouseLeft", "GamepadRightTrigger"]
reload = ["KeyR", "GamepadRightBumper"]
aim = []
secondary_throw = ["MouseRight", "KeyG", "GamepadLeftTrigger"]
interact = ["KeyE", "GamepadWest"]
flashlight = ["KeyF", "GamepadNorth"]
drop_marker = ["KeyQ", "GamepadDPadDown"]
pause = ["Escape", "GamepadStart"]
quick_save = ["F5"]
quick_load = ["F9"]
next_level = ["F6", "PageDown"]
prev_level = ["F7", "PageUp"]
hot_reload = ["F8"]
mute_music = ["KeyM"]
"#;

#[test]
fn old_files_get_the_default() {
    let (map, warnings) = InputMap::parse_toml(OLD_STOCK_CONTROLS).unwrap();
    assert!(warnings.is_empty(), "{warnings:?}");
    assert_eq!(map.bound_names(InputAction::ToggleView), names(&["KeyV", "GamepadRightThumb"]));

    // A round trip through the serialized map keeps the binding.
    let text = map.to_toml_string().unwrap();
    assert!(text.contains("toggle_view"), "{text}");
    let back: InputMap = toml::from_str(&text).unwrap();
    assert_eq!(back.bound_names(InputAction::ToggleView), names(&["KeyV", "GamepadRightThumb"]));
    assert_eq!(back, map);
    let (reparsed, warnings) = InputMap::parse_toml(&text).unwrap();
    assert!(warnings.is_empty(), "{warnings:?}");
    assert_eq!(reparsed, map);
}
