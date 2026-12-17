//! The flags `AppOptions::from_args` parses (`APP_FLAGS`) are the ones AGENTS.md's "Command-line
//! flags" entry lists: a flag added to the parser (PR 175 added `--headless-timing`) is added to
//! the guide too.

use manifold_app::{APP_FLAGS, AppOptions};

fn flags_entry() -> String {
    let guide = std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../AGENTS.md"))
        .expect("AGENTS.md is at the repository root");
    let start = guide.find("- **Command-line flags**").expect("AGENTS.md has a Command-line flags entry");
    let rest = &guide[start..];
    rest[..rest.find("\n- **").map_or(rest.len(), |i| i + 1)].to_string()
}

#[test]
fn every_app_flag_is_in_the_command_line_flags_entry() {
    let entry = flags_entry();
    let missing: Vec<&str> = APP_FLAGS
        .iter()
        .copied()
        .filter(|flag| !entry.contains(&format!("`{flag}`")) && !entry.contains(&format!("`{flag} ")))
        .collect();
    assert!(missing.is_empty(), "AGENTS.md's Command-line flags entry does not list {missing:?}");
}

#[test]
fn every_listed_flag_is_parsed() {
    // The flags the entry names in backticks that start with `--` are all known to the parser.
    let entry = flags_entry();
    let listed = entry.split('`').skip(1).step_by(2).filter_map(|s| s.split_whitespace().next()).filter(|s| {
        s.starts_with("--") && s.len() > 2 && s.chars().skip(2).all(|c| c.is_ascii_lowercase() || c == '-')
    });
    // Flags of other tools or examples that the entry mentions (`--demo-shot`, `--at`, `--fulscreen`).
    let others = ["--demo-shot", "--at", "--fulscreen", "--flag"];
    let args = |f: &str| vec![f.to_string(), "1".to_string()];
    for flag in listed.filter(|f| !others.contains(f)) {
        let opts = AppOptions::from_args(&args(flag));
        assert!(opts.unknown_flags.is_empty(), "AGENTS.md lists {flag}, which the parser does not know");
    }
}
