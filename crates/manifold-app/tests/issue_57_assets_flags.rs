//! Issue 57: `--assets` may be repeated to give an ordered search path of assets folders (a
//! game's own folder before the engine's).

use manifold_app::AppOptions;
use std::path::PathBuf;

fn args(list: &[&str]) -> Vec<String> {
    list.iter().map(|s| s.to_string()).collect()
}

#[test]
fn repeated_assets_flag_builds_the_search_path() {
    let opts = AppOptions::from_args(&args(&["--assets", "a", "--assets", "b"]));
    assert_eq!(opts.assets_dir, Some(PathBuf::from("a")));
    assert_eq!(opts.extra_assets_dirs, vec![PathBuf::from("b")]);
    assert!(opts.unknown_flags.is_empty(), "{:?}", opts.unknown_flags);

    let opts = AppOptions::from_args(&args(&["--assets", "a", "--players", "2", "--assets", "b", "--assets", "c"]));
    assert_eq!(opts.assets_dir, Some(PathBuf::from("a")));
    assert_eq!(opts.extra_assets_dirs, vec![PathBuf::from("b"), PathBuf::from("c")]);
    assert_eq!(opts.local_players, 2);

    let opts = AppOptions::from_args(&args(&["--assets", "a"]));
    assert!(opts.extra_assets_dirs.is_empty());
    assert!(AppOptions::default().extra_assets_dirs.is_empty());
}

#[test]
fn resolved_dirs_skip_missing_folders() {
    let root = std::env::temp_dir().join(format!("manifold_issue57_app_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let (game, engine, missing) = (root.join("game"), root.join("engine"), root.join("missing"));
    std::fs::create_dir_all(&game).unwrap();
    std::fs::create_dir_all(&engine).unwrap();

    let opts = AppOptions {
        assets_dir: Some(game.clone()),
        // The game folder again under another spelling: listed once.
        extra_assets_dirs: vec![missing.clone(), engine.clone(), engine.join("..").join("game")],
        ..AppOptions::default()
    };
    let dirs = opts.resolved_assets_dirs();
    let first = opts.resolved_assets_dir();
    let _ = std::fs::remove_dir_all(&root);

    assert_eq!(dirs.first(), Some(&game), "the first folder comes first, as given: {dirs:?}");
    assert!(dirs.contains(&engine), "{dirs:?}");
    assert!(!dirs.contains(&missing), "a folder that does not exist is skipped: {dirs:?}");
    assert!(!dirs.contains(&engine.join("..").join("game")), "duplicates are removed: {dirs:?}");
    let game_pos = dirs.iter().position(|d| d == &game).unwrap();
    let engine_pos = dirs.iter().position(|d| d == &engine).unwrap();
    assert!(game_pos < engine_pos, "{dirs:?}");
    assert_eq!(first, Some(game), "resolved_assets_dir is still the first folder");
}

/// Set on the child process only: the folders `game`, `engine` and `explicit` live under it.
const CHILD_ROOT: &str = "MANIFOLD_ISSUE_57_CHILD_ROOT";

#[test]
fn env_path_list_is_searched_in_order() {
    let root = std::env::temp_dir().join(format!("manifold_issue57_env_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    for d in ["game", "engine", "explicit"] {
        std::fs::create_dir_all(root.join(d)).unwrap();
    }
    let list = std::env::join_paths([root.join("game"), root.join("missing"), root.join("engine")]).unwrap();
    // The variable is set on a child run of this test binary, never in this process.
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "env_child", "--nocapture", "--test-threads=1"])
        .env(CHILD_ROOT, &root)
        .env(manifold_app::ASSETS_DIR_ENV, list)
        .output()
        .unwrap();
    let _ = std::fs::remove_dir_all(&root);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "child failed:\n{stdout}\n{stderr}");
    assert!(stdout.contains("1 passed"), "the child test ran:\n{stdout}");
    assert!(stderr.contains("missing"), "the missing list entry is reported:\n{stderr}");
}

/// Set on the child process only: `game` (never created) and `engine` live under it.
const SKIP_CHILD_ROOT: &str = "MANIFOLD_ISSUE_57_SKIP_CHILD_ROOT";

/// Stderr of `skip_child` run with `--assets <root>/game --assets <root>/engine`, where the game
/// folder does not exist and the engine folder exists when `engine_exists`.
fn skip_child_stderr(tag: &str, engine_exists: bool) -> String {
    let root = std::env::temp_dir().join(format!("manifold_issue57_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    if engine_exists {
        std::fs::create_dir_all(root.join("engine")).unwrap();
    }
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "skip_child", "--nocapture", "--test-threads=1"])
        .env(SKIP_CHILD_ROOT, &root)
        .env_remove(manifold_app::ASSETS_DIR_ENV)
        .output()
        .unwrap();
    let _ = std::fs::remove_dir_all(&root);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(out.status.success(), "child failed:\n{stdout}\n{stderr}");
    assert!(stdout.contains("1 passed"), "the child test ran:\n{stdout}");
    stderr
}

/// A missing first `--assets` folder is skipped and stderr names the folder used instead; "no
/// assets folder found" is said only when no folder of the search path exists.
#[test]
fn missing_first_folder_is_reported_as_skipped() {
    let stderr = skip_child_stderr("skip", true);
    assert!(stderr.contains("does not exist; it is skipped"), "{stderr}");
    assert!(stderr.contains("using assets from") && stderr.contains("engine"), "the folder used is named:\n{stderr}");
    assert!(!stderr.contains("no assets folder found"), "a later folder is used:\n{stderr}");

    let stderr = skip_child_stderr("skip_none", false);
    assert!(stderr.contains("no assets folder found"), "no folder of the search path exists:\n{stderr}");
}

/// Runs only as the child of `missing_first_folder_is_reported_as_skipped`.
#[test]
fn skip_child() {
    let Some(root) = std::env::var_os(SKIP_CHILD_ROOT).map(PathBuf::from) else { return };
    let (game, engine) = (root.join("game"), root.join("engine"));
    let opts =
        AppOptions::from_args(&args(&["--assets", game.to_str().unwrap(), "--assets", engine.to_str().unwrap()]));
    let dirs = opts.resolved_assets_dirs();
    if engine.is_dir() {
        assert_eq!(dirs, vec![engine]);
    } else {
        assert!(dirs.is_empty(), "{dirs:?}");
    }
}

/// Runs only as the child of `env_path_list_is_searched_in_order`.
#[test]
fn env_child() {
    let Some(root) = std::env::var_os(CHILD_ROOT).map(PathBuf::from) else { return };
    let (game, engine, explicit) = (root.join("game"), root.join("engine"), root.join("explicit"));

    // Without --assets the list's first folder is the main one; the rest follow in order.
    let opts = AppOptions::default();
    assert_eq!(opts.resolved_assets_dir(), Some(game.clone()));
    assert_eq!(opts.resolved_assets_dirs(), vec![game.clone(), engine.clone()]);

    // With --assets the whole list comes after the explicit folders.
    let opts = AppOptions::from_args(&args(&["--assets", explicit.to_str().unwrap()]));
    assert_eq!(opts.resolved_assets_dirs(), vec![explicit, game, engine]);
}

/// Set on the child process only: `MANIFOLD_ASSETS_DIR` starts with a missing entry before `real`,
/// while cwd contains an unrelated `./assets` folder that must not overtake `MANIFOLD_ASSETS_DIR`.
const MISSING_FIRST_ENV_ROOT: &str = "MANIFOLD_ISSUE_57_MISSING_FIRST_ENV";

#[test]
fn env_path_list_skips_missing_first_entry_before_cwd_fallback() {
    let root = std::env::temp_dir().join(format!("manifold_issue57_env_first_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let (cwd_assets, real) = (root.join("assets"), root.join("real"));
    std::fs::create_dir_all(&cwd_assets).unwrap();
    std::fs::create_dir_all(&real).unwrap();
    let list = std::env::join_paths([root.join("missing"), real.clone()]).unwrap();
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .current_dir(&root)
        .args(["--exact", "env_missing_first_child", "--nocapture", "--test-threads=1"])
        .env(MISSING_FIRST_ENV_ROOT, &root)
        .env(manifold_app::ASSETS_DIR_ENV, list)
        .output()
        .unwrap();
    let _ = std::fs::remove_dir_all(&root);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "child failed:\n{stdout}\n{stderr}");
    assert!(stdout.contains("1 passed"), "the child test ran:\n{stdout}");
    assert!(stderr.contains("missing"), "the missing entry is reported:\n{stderr}");
    assert!(!stderr.contains("no assets folder found"), "valid env entry was found:\n{stderr}");
}

/// Runs only as the child of `env_path_list_skips_missing_first_entry_before_cwd_fallback`.
#[test]
fn env_missing_first_child() {
    let Some(root) = std::env::var_os(MISSING_FIRST_ENV_ROOT).map(PathBuf::from) else { return };
    let real = root.join("real");
    let opts = AppOptions::default();
    assert_eq!(opts.resolved_assets_dir(), Some(real.clone()));
    assert_eq!(opts.resolved_assets_dirs(), vec![real]);
}
