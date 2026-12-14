//! Unknown command-line flags are reported (stderr warning + `AppOptions::unknown_flags`), flags a
//! game declares with `AppOptions::from_args_with` are not, and a known value flag given without
//! its value is warned about.

use manifold_app::{APP_FLAGS, AppOptions, SplitDirection, is_known_app_flag};
use manifold_core::view::MAX_PLAYERS;
use manifold_render::RayQuality;
use std::path::Path;
use std::process::Command;

fn args(a: &[&str]) -> Vec<String> {
    a.iter().map(|s| s.to_string()).collect()
}

fn parse(a: &[&str]) -> AppOptions {
    AppOptions::from_args(&args(a))
}

/// Environment variable that makes [`stderr_child`] parse the arguments it names.
const CHILD_ENV: &str = "MANIFOLD_ISSUE_79_CHILD_ARGS";

/// Runs [`stderr_child`] in a child process with `argv` (joined by spaces) and returns what the
/// parser printed on stderr.
fn stderr_of_parse(argv: &str) -> String {
    let out = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "stderr_child", "--nocapture", "--test-threads=1"])
        .env(CHILD_ENV, argv)
        .output()
        .expect("run the test binary again");
    assert!(out.status.success(), "child failed: {}", String::from_utf8_lossy(&out.stderr));
    String::from_utf8_lossy(&out.stderr).into_owned()
}

/// Not a check of its own: parses the arguments in [`CHILD_ENV`] (when set) so that
/// [`stderr_of_parse`] can read the warnings from a separate process.
#[test]
fn stderr_child() {
    if let Ok(argv) = std::env::var(CHILD_ENV) {
        let a: Vec<String> = argv.split(' ').filter(|s| !s.is_empty()).map(String::from).collect();
        let _ = AppOptions::from_args_with(&a, &["--demo-shot"]);
    }
}

#[test]
fn typos_are_reported_with_a_hint() {
    let o = parse(&["--fulscreen", "--player", "2"]);
    assert_eq!(o.unknown_flags, vec!["--fulscreen".to_string(), "--player".to_string()], "the 2 is not a flag");
    assert!(!o.fullscreen);
    assert_eq!(o.local_players, 1);

    let err = stderr_of_parse("--fulscreen --player 2");
    assert!(err.contains("unknown flag '--fulscreen' (did you mean '--fullscreen'?)"), "stderr: {err}");
    assert!(err.contains("unknown flag '--player' (did you mean '--players'?)"), "stderr: {err}");
    assert!(err.contains("AppOptions::from_args_with"), "the warning says how a game declares its flags: {err}");
    assert!(!err.contains("'2'"), "a value is not a flag: {err}");
}

#[test]
fn far_typos_get_no_hint_and_equals_syntax_is_explained() {
    let o = parse(&["--zzzzzzzz", "--size=800x600", "--fullscreen=yes"]);
    assert_eq!(o.unknown_flags, args(&["--zzzzzzzz", "--size=800x600", "--fullscreen=yes"]));
    assert_eq!(o.initial_size, (1280, 720), "--size=... is not parsed");
    assert!(!o.fullscreen);

    let err = stderr_of_parse("--zzzzzzzz --size=800x600 --fullscreen=yes");
    assert!(err.contains("unknown flag '--zzzzzzzz'; it is ignored"), "no hint for a far miss: {err}");
    assert!(
        err.contains("unknown flag '--size=800x600' (did you mean '--size'? put the value after a space, not '=')"),
        "stderr: {err}"
    );
    assert!(
        err.contains("unknown flag '--fullscreen=yes' (did you mean '--fullscreen'? it takes no value)"),
        "stderr: {err}"
    );
    // A typo of a declared game flag is pointed at the game's flag.
    let err = stderr_of_parse("--demo-shto x.png");
    assert!(err.contains("unknown flag '--demo-shto' (did you mean '--demo-shot'?)"), "stderr: {err}");
}

#[test]
fn declared_game_flags_are_quiet() {
    let o = AppOptions::from_args_with(&args(&["--demo-shot", "out.png", "--quality", "low"]), &["--demo-shot"]);
    assert!(o.unknown_flags.is_empty(), "{:?}", o.unknown_flags);
    assert_eq!(o.render_config.quality, RayQuality::Low);
    // A game flag without a value does not swallow the next flag.
    let o = AppOptions::from_args_with(&args(&["--demo-shot", "--fullscreen", "--at", "3"]), &["--demo-shot", "--at"]);
    assert!(o.unknown_flags.is_empty(), "{:?}", o.unknown_flags);
    assert!(o.fullscreen);

    let err = stderr_of_parse("--demo-shot out.png --quality low");
    assert!(!err.contains("manifold-app"), "nothing to warn about: {err}");
}

#[test]
fn bare_double_dash_ends_flag_parsing() {
    let o = parse(&["--quality", "low", "--", "--anything", "--fullscreen"]);
    assert!(o.unknown_flags.is_empty(), "{:?}", o.unknown_flags);
    assert_eq!(o.render_config.quality, RayQuality::Low);
    assert!(!o.fullscreen, "flags after -- are not the app's");
}

#[test]
fn known_flags_unchanged() {
    let o = parse(&["--assets", "x/assets", "--size", "0x0", "--quality", "ultra"]);
    assert_eq!(o.assets_dir.as_deref(), Some(Path::new("x/assets")));
    assert_eq!(o.initial_size, (1280, 720), "0x0 is rejected");
    assert_eq!(o.render_config.quality, RayQuality::Ultra);
    assert!(!o.fullscreen);
    assert!(o.unknown_flags.is_empty());

    assert!(parse(&["--fullscreen"]).fullscreen);
    assert!(!parse(&["--fullscreen", "--windowed"]).fullscreen);
    let o = parse(&["--windowed", "--size", "800x600", "--fullscreen"]);
    assert!(o.fullscreen);
    assert_eq!((o.initial_size, o.render_config.output_size), ((800, 600), (800, 600)));
    assert!(o.unknown_flags.is_empty());

    let o = parse(&[
        "--players",
        "2",
        "--split",
        "vertical",
        "--quality",
        "low",
        "--headless-shot",
        "s.png",
    ]);
    assert_eq!((o.local_players, o.split), (2, SplitDirection::Vertical));
    assert_eq!(o.render_config.quality, RayQuality::Low);
    assert_eq!(o.headless_shot.as_deref(), Some(Path::new("s.png")));
    assert!(o.unknown_flags.is_empty());
    assert_eq!(parse(&["--players", "4", "--backend", "auto"]).local_players, MAX_PLAYERS);
    // Bad values are refused as before and are not unknown flags.
    let o = parse(&["--players", "two", "--split", "diagonal", "--backend", "x", "--quality", "x"]);
    assert_eq!((o.local_players, o.split), (1, SplitDirection::Horizontal));
    assert!(o.unknown_flags.is_empty(), "{:?}", o.unknown_flags);
    assert!(AppOptions::default().unknown_flags.is_empty());

    for f in APP_FLAGS {
        assert!(is_known_app_flag(f), "{f}");
    }
    assert!(!is_known_app_flag("--player"));
    assert!(!is_known_app_flag("--size=1x1"));
}

#[test]
fn missing_value_is_reported() {
    let o = parse(&["--size"]);
    assert_eq!(o.initial_size, (1280, 720), "size unchanged");
    assert!(o.unknown_flags.is_empty(), "--size is known, only its value is missing");

    let err = stderr_of_parse("--quality low --size");
    assert!(err.contains("--size needs a value"), "stderr: {err}");
    assert!(!err.contains("unknown flag"), "stderr: {err}");
}
