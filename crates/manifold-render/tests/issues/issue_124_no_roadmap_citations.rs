//! Issue #124 cleanup: the old roadmap document is not in the repository, so no comment in the
//! engine's crates may send a reader there (the realism demo's checks are documented in
//! `docs/ARCHITECTURE.md`).

use std::path::{Path, PathBuf};

fn rust_and_wgsl_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            if path.file_name().is_some_and(|n| n != "target") {
                rust_and_wgsl_files(&path, out);
            }
        } else if path.extension().is_some_and(|e| e == "rs" || e == "wgsl") {
            out.push(path);
        }
    }
}

#[test]
fn no_comment_in_the_engine_crates_cites_the_missing_roadmap() {
    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).parent().expect("crates folder");
    let mut files = Vec::new();
    rust_and_wgsl_files(crates, &mut files);
    assert!(files.len() > 100, "found only {} source files under {}", files.len(), crates.display());

    // Split so that this file does not cite it either.
    let needle = ["ROAD", "MAP"].concat();
    let mut citations = Vec::new();
    for file in &files {
        let Ok(text) = std::fs::read_to_string(file) else {
            continue;
        };
        for (i, line) in text.lines().enumerate() {
            if line.trim_start().starts_with("//") && line.contains(&needle) {
                citations.push(format!("{}:{}: {}", file.display(), i + 1, line.trim()));
            }
        }
    }
    assert!(citations.is_empty(), "comments cite a file that is not in the repository:\n{}", citations.join("\n"));
}
