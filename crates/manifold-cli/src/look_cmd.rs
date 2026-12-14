//! `manifold look-hashes`: render the six built-in fixture scenes and print one FNV-1a 64 hash
//! pair per case (stylised regression reference).

use manifold_render::BackendPreference;
use manifold_render::create_headless_context;
use manifold_render::fixtures::{ALL_FIXTURES, FixtureId, run_look_hashes};
use std::fs;
use std::path::PathBuf;

fn valid_fixture_names() -> String {
    ALL_FIXTURES.iter().map(|id| id.name()).collect::<Vec<_>>().join(", ")
}

pub fn cmd_look_hashes(args: &[String]) -> Result<(), String> {
    let mut only: Option<FixtureId> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut backend = BackendPreference::Auto;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--fixture" if i + 1 < args.len() => {
                let name = &args[i + 1];
                let id = FixtureId::from_name(name).ok_or_else(|| {
                    format!("unknown --fixture '{name}' (expected one of: {})", valid_fixture_names())
                })?;
                only = Some(id);
                i += 2;
            }
            "--out" if i + 1 < args.len() => {
                out_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--backend" if i + 1 < args.len() => {
                backend = crate::parse_backend(&args[i + 1])?;
                i += 2;
            }
            other => {
                return Err(format!("unknown or incomplete option '{other}' for look-hashes"));
            }
        }
    }

    let ctx = create_headless_context(backend)?;
    let ids: &[FixtureId] = match only {
        Some(ref id) => std::slice::from_ref(id),
        None => &ALL_FIXTURES,
    };
    let mut all_lines = Vec::with_capacity(ids.len() * 13);
    for &id in ids {
        let lines = run_look_hashes(&ctx, Some(id));
        for line in &lines {
            println!("{line}");
        }
        all_lines.extend(lines);
    }
    if let Some(path) = &out_path {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| format!("create dir error: {e}"))?;
        }
        let mut body = all_lines.join("\n");
        if !body.is_empty() {
            body.push('\n');
        }
        fs::write(path, body).map_err(|e| format!("write error: {e}"))?;
    }
    eprintln!("look-hashes: {} cases on {} [{:?}]", all_lines.len(), ctx.info.name, ctx.info.backend);
    Ok(())
}
