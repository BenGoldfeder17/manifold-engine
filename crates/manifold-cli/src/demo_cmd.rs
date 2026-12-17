//! `manifold realism-demo` — Headless realism proof runner (`R56a` / `R56b`).
//!
//! Builds the budget set, density set, L2 world, leak room, and P8 world solely from
//! `manifold_assets::realism_kit` + `WorldBuilder`, renders poses `P1`–`P9`, evaluates Checks 1–16
//! (`docs/ARCHITECTURE.md`, "Realism demo checks"), and writes `report.md`, `report.json`, pose
//! PNGs, side-by-side GPU vs CPU reference comparison strips, and `sky_physical.hdr` into `--out`.

use manifold_render::realism_demo::{DemoPoseId, DemoRunConfig, DemoSet, run_demo_suite};
use manifold_render::{BackendPreference, create_headless_context, physical_mode_support};
use std::path::PathBuf;

pub const USAGE: &str = "\
manifold realism-demo [--set budget|density|all] [--reduced] [--out DIR]
    [--reference-spp N] [--skip-bench] [--poses LIST] [--backend auto|vulkan|dx12|metal] [--strict]

Build the code-generated realism demo from the realism kit (zero stock content), render poses
P1-P9 headlessly, evaluate Checks 1-16 (docs/ARCHITECTURE.md, \"Realism demo checks\"), and write
report.md, report.json, pose PNGs, side-by-side GPU vs CPU reference strips, and sky_physical.hdr
into --out. Some checks are known to fail (the report marks them `FAIL (known)` and says why);
the last line printed counts the failures that are known and the ones that are not.

OPTIONS:
  --set SET             Scene set: budget (default), density, or all
  --reduced             Use KitProfile::Quick and reduced resolutions/counts for fast runs
  --out DIR             Output directory for report.md, report.json, and PNGs (default out/realism-demo)
  --reference-spp N     Samples per pixel for R74 CPU reference crops (default 1024 full, 64 reduced)
  --skip-bench          Skip multi-frame Check 1 pass benchmarks
  --poses LIST          Comma-separated subset of poses (p1,p2,p3,p4,p5,p6,p7,p8,p9_contact,p9_leak)
  --backend NAME        GPU backend: auto|vulkan|dx12|metal (default auto)
  --strict              Exit with an error when a check fails that is not a known issue, or
                        a known issue measures worse than recorded (without it the exit
                        code is 0 whatever the checks say)";

#[derive(Clone, Debug, PartialEq)]
struct ParsedArgs {
    set: DemoSet,
    reduced: bool,
    out_dir: PathBuf,
    reference_spp: Option<u32>,
    skip_bench: bool,
    poses: Vec<DemoPoseId>,
    backend: BackendPreference,
    strict: bool,
}

fn parse_backend(v: &str) -> Result<BackendPreference, String> {
    match v.trim().to_ascii_lowercase().as_str() {
        "auto" => Ok(BackendPreference::Auto),
        "vulkan" | "vk" => Ok(BackendPreference::Vulkan),
        "dx12" | "d3d12" => Ok(BackendPreference::Dx12),
        "metal" | "mtl" => Ok(BackendPreference::Metal),
        other => Err(format!("unknown --backend '{other}' (expected auto|vulkan|dx12|metal)")),
    }
}

fn parse_args(args: &[String]) -> Result<ParsedArgs, String> {
    let mut set = DemoSet::Budget;
    let mut reduced = false;
    let mut out_dir = PathBuf::from("out/realism-demo");
    let mut reference_spp: Option<u32> = None;
    let mut skip_bench = false;
    let mut poses: Vec<DemoPoseId> = Vec::new();
    let mut backend = BackendPreference::Auto;
    let mut strict = false;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--set" => {
                let v = args.get(i + 1).ok_or("missing value after --set")?;
                set = DemoSet::from_name(v)
                    .ok_or_else(|| format!("unknown --set '{v}' (expected budget|density|all)"))?;
                i += 2;
            }
            "--reduced" => {
                reduced = true;
                i += 1;
            }
            "--out" => {
                let v = args.get(i + 1).ok_or("missing value after --out")?;
                out_dir = PathBuf::from(v);
                i += 2;
            }
            "--reference-spp" => {
                let v = args.get(i + 1).ok_or("missing value after --reference-spp")?;
                let spp = v
                    .parse::<u32>()
                    .map_err(|_| format!("invalid --reference-spp '{v}' (expected positive integer)"))?;
                if spp == 0 {
                    return Err("--reference-spp must be >= 1".to_string());
                }
                reference_spp = Some(spp);
                i += 2;
            }
            "--skip-bench" => {
                skip_bench = true;
                i += 1;
            }
            "--poses" => {
                let v = args.get(i + 1).ok_or("missing value after --poses")?;
                for tok in v.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                    let pid = DemoPoseId::from_name(tok).ok_or_else(|| {
                        format!("unknown pose '{tok}' (expected p1,p2,p3,p4,p5,p6,p7,p8,p9_contact,p9_leak)")
                    })?;
                    if !poses.contains(&pid) {
                        poses.push(pid);
                    }
                }
                if poses.is_empty() {
                    return Err("--poses list cannot be empty".to_string());
                }
                i += 2;
            }
            "--backend" => {
                let v = args.get(i + 1).ok_or("missing value after --backend")?;
                backend = parse_backend(v)?;
                i += 2;
            }
            "--strict" => {
                strict = true;
                i += 1;
            }
            other => {
                return Err(format!(
                    "unknown flag '{other}' for `manifold realism-demo`. Run `manifold realism-demo --help`."
                ));
            }
        }
    }

    Ok(ParsedArgs { set, reduced, out_dir, reference_spp, skip_bench, poses, backend, strict })
}

pub fn cmd_realism_demo(args: &[String]) -> Result<(), String> {
    let parsed = parse_args(args)?;
    let ctx = create_headless_context(parsed.backend)?;
    physical_mode_support(&ctx.adapter)?;

    let spp = parsed.reference_spp.unwrap_or(if parsed.reduced { 64 } else { 1024 });
    let cfg = DemoRunConfig {
        set: parsed.set,
        reduced: parsed.reduced,
        out_dir: Some(parsed.out_dir.clone()),
        reference_spp: spp,
        skip_bench: parsed.skip_bench,
        poses: parsed.poses,
    };

    let report = run_demo_suite(&ctx, &cfg)?;
    let json =
        serde_json::to_string_pretty(&report).map_err(|e| format!("failed to serialise demo report JSON: {e}"))?;
    let json_path = parsed.out_dir.join("report.json");
    std::fs::write(&json_path, json).map_err(|e| format!("failed to write '{}': {e}", json_path.display()))?;

    println!("{}", report.to_markdown());
    println!(
        "Wrote report.md, report.json, and {} artifacts to '{}'.",
        report.written_files.len(),
        parsed.out_dir.display()
    );
    println!("Realism demo: {}.", report.failure_summary());
    let unexpected = report.unexpected_failures();
    if parsed.strict && unexpected > 0 {
        return Err(format!(
            "realism-demo --strict: {unexpected} check(s) failed that are not known issues or are worse than recorded (see '{}')",
            parsed.out_dir.join("report.md").display()
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(list: &[&str]) -> Vec<String> {
        list.iter().map(|v| (*v).to_string()).collect()
    }

    #[test]
    fn parses_defaults_and_flags() {
        let def = parse_args(&[]).expect("defaults");
        assert_eq!(def.set, DemoSet::Budget);
        assert!(!def.reduced);
        assert!(!def.skip_bench);
        assert!(def.poses.is_empty());
        assert!(!def.strict, "the exit code does not depend on the checks unless asked");
        assert!(parse_args(&s(&["--reduced", "--strict"])).expect("strict").strict);
        assert!(USAGE.contains("--strict"));

        let custom = parse_args(&s(&[
            "--set",
            "all",
            "--reduced",
            "--out",
            "tmp/demo",
            "--reference-spp",
            "128",
            "--skip-bench",
            "--poses",
            "p1,p2,p9_contact",
            "--backend",
            "vulkan",
        ]))
        .expect("custom flags");
        assert_eq!(custom.set, DemoSet::All);
        assert!(custom.reduced);
        assert_eq!(custom.out_dir, PathBuf::from("tmp/demo"));
        assert_eq!(custom.reference_spp, Some(128));
        assert!(custom.skip_bench);
        assert_eq!(
            custom.poses,
            vec![
                DemoPoseId::P1ExteriorWide,
                DemoPoseId::P2InteriorWindowPortal,
                DemoPoseId::P9ContactBox
            ]
        );
        assert_eq!(custom.backend, BackendPreference::Vulkan);
    }

    #[test]
    fn rejects_bad_flags_and_values() {
        assert!(parse_args(&s(&["--nope"])).is_err());
        assert!(parse_args(&s(&["--set", "mega"])).is_err());
        assert!(parse_args(&s(&["--reference-spp", "0"])).is_err());
        assert!(parse_args(&s(&["--poses", "p99"])).is_err());
        assert!(parse_args(&s(&["--backend", "opengl"])).is_err());
    }
}
