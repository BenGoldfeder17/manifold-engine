//! `--help` and `-h` print a subcommand's options and exit without rendering or writing anything
//! (GitHub issue 35: `manifold shot --help` used to render the default scene and overwrite
//! `out/shot.png`).

use std::path::{Path, PathBuf};
use std::process::Command;

const SUBCOMMANDS: &[&[&str]] = &[
    &["info"],
    &["asset"],
    &["make"],
    &["make", "mesh"],
    &["make", "level"],
    &["asset", "import"],
    &["asset", "preview"],
    &["bake-assets"],
    &["audio"],
    &["audio", "preview"],
    &["levels"],
    &["levels", "validate"],
    &["validate"],
    &["shot"],
    &["playtest"],
    &["map"],
    &["agree"],
    &["bench"],
    &["new"],
    &["look-hashes"],
    &["compile-times"],
    &["realism-reference"],
    &["realism-demo"],
];

fn scratch_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("manifold_cli_help_{}_{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create scratch dir");
    dir
}

fn files_under(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for entry in std::fs::read_dir(&d).into_iter().flatten().flatten() {
            let p = entry.path();
            if p.is_dir() {
                stack.push(p.clone());
            }
            out.push(p);
        }
    }
    out
}

fn run_help(cwd: &Path, args: &[&str]) -> (bool, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_manifold"))
        .args(args)
        .current_dir(cwd)
        // Never pick up a real assets folder or GPU work from the environment.
        .env_remove("MANIFOLD_ASSETS_DIR")
        .output()
        .expect("run the manifold binary");
    let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    (out.status.success(), text)
}

#[test]
fn every_subcommand_prints_help_and_writes_nothing() {
    let dir = scratch_dir("all");
    for sub in SUBCOMMANDS {
        for flag in ["--help", "-h"] {
            let mut args: Vec<&str> = sub.to_vec();
            args.push(flag);
            let (ok, text) = run_help(&dir, &args);
            assert!(ok, "`manifold {}` failed:\n{text}", args.join(" "));
            assert!(
                text.contains("manifold") || text.contains("MANIFOLD"),
                "`manifold {}` printed no usage text:\n{text}",
                args.join(" ")
            );
            let written = files_under(&dir);
            assert!(written.is_empty(), "`manifold {}` wrote {written:?}", args.join(" "));
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn help_wins_wherever_it_appears_and_leaves_existing_files_alone() {
    let dir = scratch_dir("position");
    // A previous screenshot must survive `--help`.
    std::fs::create_dir_all(dir.join("out")).unwrap();
    std::fs::write(dir.join("out/shot.png"), b"keep me").unwrap();
    std::fs::write(dir.join("out/map.png"), b"keep me too").unwrap();
    for args in [
        &["shot", "--size", "64x36", "--help"][..],
        &["shot", "-h", "--out", "out/shot.png"][..],
        &["map", "--out", "out/map.png", "--help"][..],
        &["validate", "--blueprint", "missing.toml", "-h"][..],
    ] {
        let (ok, text) = run_help(&dir, args);
        assert!(ok, "`manifold {}` failed:\n{text}", args.join(" "));
    }
    assert_eq!(std::fs::read(dir.join("out/shot.png")).unwrap(), b"keep me");
    assert_eq!(std::fs::read(dir.join("out/map.png")).unwrap(), b"keep me too");
    assert_eq!(files_under(&dir).len(), 3, "only the two files and out/ itself");
    let _ = std::fs::remove_dir_all(&dir);
}
