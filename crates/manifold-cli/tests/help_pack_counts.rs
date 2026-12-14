//! The top-level `manifold --help` describes the Starter Content pack with the counts that
//! `manifold bake-assets` really writes (it said 836+ files and 64 `.wav` files after the pack
//! had grown to 837 files and 65).

use std::path::{Path, PathBuf};
use std::process::Command;

fn scratch_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("manifold_cli_pack_counts_{}_{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create scratch dir");
    dir
}

/// Every file under `dir`, at any depth.
fn files_under(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for entry in std::fs::read_dir(&d).expect("read baked folder").flatten() {
            let p = entry.path();
            if p.is_dir() {
                stack.push(p);
            } else {
                out.push(p);
            }
        }
    }
    out
}

fn count(files: &[PathBuf], root: &Path, folder: &str, ext: &str) -> usize {
    files
        .iter()
        .filter(|p| folder.is_empty() || p.strip_prefix(root).is_ok_and(|rel| rel.starts_with(folder)))
        .filter(|p| p.extension().is_some_and(|e| e == ext))
        .count()
}

fn run(cwd: &Path, args: &[&str]) -> String {
    let out = Command::new(env!("CARGO_BIN_EXE_manifold"))
        .args(args)
        .current_dir(cwd)
        .env_remove("MANIFOLD_ASSETS_DIR")
        .output()
        .expect("run the manifold binary");
    assert!(out.status.success(), "manifold {args:?} failed: {}", String::from_utf8_lossy(&out.stderr));
    String::from_utf8_lossy(&out.stdout).into_owned()
}

#[test]
fn top_level_help_gives_the_counts_bake_assets_writes() {
    let dir = scratch_dir("bake");
    run(&dir, &["bake-assets", "--dir", "pack"]);
    let root = dir.join("pack");
    let files = files_under(&root);

    let total = files.len();
    let glb = count(&files, &root, "meshes", "glb");
    let materials = count(&files, &root, "materials", "toml");
    let wavs = count(&files, &root, "", "wav");
    let skies = count(&files, &root, "environments", "toml");
    let npcs = count(&files, &root, "npcs", "toml");
    let levels = files
        .iter()
        .filter(|p| p.strip_prefix(&root).is_ok_and(|rel| rel.starts_with("levels")))
        .filter(|p| p.extension().is_some_and(|e| e == "toml"))
        .filter(|p| p.file_name().is_some_and(|n| n != "level_playlist.toml"))
        .count();

    let help = run(&dir, &["--help"]);
    let line = help
        .lines()
        .map(str::trim)
        .find(|l| l.starts_with("bake-assets"))
        .unwrap_or_else(|| panic!("no bake-assets line in the top-level help:\n{help}"));
    for expected in [
        format!("{total}-file"),
        format!("{glb} .glb"),
        format!("{materials} PBR"),
        format!("{wavs} .wav"),
        format!("{skies} skies"),
        format!("{npcs} NPC templates"),
        format!("{levels} levels"),
    ] {
        assert!(line.contains(&expected), "the help's pack line should say '{expected}': {line}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}
