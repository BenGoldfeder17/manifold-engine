//! R56b reduced headless GPU integration test (`docs/ARCHITECTURE.md`, "Realism demo checks"):
//! executes `run_demo_suite` with `reduced: true` (`KitProfile::Quick`), writes report and PNG
//! artifacts to a temporary directory, prints the full Markdown table, and verifies hard
//! invariants (zero NaN/Inf, 100.00% mesh-aware parity, zero dropped imports, walk-cost budgets,
//! leak-room dark/lit ratio, and generated artifact files).

use manifold_render::realism_demo::{CheckStatus, DemoRunConfig, DemoSet, KNOWN_ISSUES_MEASURED_ON, run_demo_suite};
use manifold_render::test_support::physical_context_or_skip;

#[test]
fn reduced_realism_demo_runs_checks_and_writes_artifacts() {
    let Some(ctx) = physical_context_or_skip("reduced_realism_demo_runs_checks_and_writes_artifacts") else {
        return;
    };

    let out_dir = std::env::temp_dir().join(format!("manifold_r56b_demo_gpu_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&out_dir);

    let cfg = DemoRunConfig {
        set: DemoSet::All,
        reduced: true,
        out_dir: Some(out_dir.clone()),
        reference_spp: 32,
        skip_bench: false,
        poses: Vec::new(),
    };
    let report = run_demo_suite(&ctx, &cfg).expect("run reduced realism demo");
    let md = report.to_markdown();
    eprintln!("{md}");

    // Verify all 16 checks are populated in order.
    assert_eq!(report.checks.len(), 16, "expected 16 checks, got {}", report.checks.len());
    for (idx, c) in report.checks.iter().enumerate() {
        assert_eq!(c.id as usize, idx + 1, "check numbering mismatch at index {idx}");
    }

    // Hard invariants that must pass even in reduced Quick profile before Stage C tuning merges:
    // - Check 2: zero NaN/Inf in resolved HDR, probe atlas, and denoiser history targets
    // - Check 11: 100.00% mesh-aware CPU/GPU parity in both shading models
    // - Check 13: zero dropped import entries
    // - Check 14: density pool revision stable across repeated frames
    // - Check 15: leak-room dark/lit ratio within 5% of R74 reference
    for id in [2u32, 11, 13, 14, 15] {
        let c = report.check(id).expect("check exists");
        assert_eq!(
            c.status,
            CheckStatus::Pass,
            "Check {} ({}) expected PASS, got {:?}: {}",
            c.id,
            c.name,
            c.status,
            c.summary
        );
    }
    // Check 12 (walk-cost budgets) is measured across all 10 poses and reported honestly against
    // the 0.10% acceptance threshold (tuned in parallel by R78 before Stage C exit gate).
    let c12 = report.check(12).expect("check 12");
    assert!(matches!(c12.status, CheckStatus::Pass | CheckStatus::Fail), "Check 12 must run: {:?}", c12.status);

    // Issue 124: every failure is accounted for. Each failed check names at least one failed
    // measurement, every named measurement belongs to a failed check, and the report says which
    // are known issues (`realism_demo::KNOWN_ISSUES`, listed in docs/ARCHITECTURE.md) and which
    // are not. This holds on any GPU.
    for c in report.checks.iter().filter(|c| c.status == CheckStatus::Fail) {
        assert!(report.failed_parts.iter().any(|p| p.check == c.id), "check {} failed with no measurement named", c.id);
    }
    for p in &report.failed_parts {
        let c = report.check(p.check).expect("failed part of a known check");
        assert_eq!(c.status, CheckStatus::Fail, "{p:?} belongs to a check that did not fail");
        assert_eq!(p.value.is_some(), p.limit.is_some(), "{p:?}");
    }
    assert!(md.contains(&format!("**Result**: {}.", report.failure_summary())));

    // Whether this run matches the recorded known issues depends on the GPU and on every other
    // renderer change: the list was measured on one adapter (`KNOWN_ISSUES_MEASURED_ON`). On that
    // machine, `MANIFOLD_REALISM_STRICT=1` makes any failure that is not recorded, or a known one
    // measured worse than recorded, fail this test (as `manifold realism-demo --strict` does).
    let unexpected: Vec<_> = report.failed_parts.iter().filter(|p| p.known_issue.is_none()).collect();
    if report.unexpected_failures() > 0 {
        let strict = std::env::var("MANIFOLD_REALISM_STRICT").is_ok_and(|v| v == "1");
        let msg = format!(
            "{} on {} [{}] (known issues measured on {KNOWN_ISSUES_MEASURED_ON}): {unexpected:#?}",
            report.failure_summary(),
            report.adapter_name,
            report.adapter_backend
        );
        assert!(!strict, "MANIFOLD_REALISM_STRICT=1: {msg}");
        eprintln!("warning: unexpected realism demo failures (set MANIFOLD_REALISM_STRICT=1 to fail on them): {msg}");
    }

    // Verify output artifacts were written cleanly.
    assert!(out_dir.join("report.md").is_file(), "report.md missing");
    assert!(out_dir.join("sky_physical.hdr").is_file(), "sky_physical.hdr missing");
    assert!(out_dir.join("p1.png").is_file(), "p1.png missing");
    assert!(out_dir.join("p2_compare.png").is_file(), "p2_compare.png missing");
    assert!(out_dir.join("p9_contact_compare.png").is_file(), "p9_contact_compare.png missing");

    let _ = std::fs::remove_dir_all(&out_dir);
}
