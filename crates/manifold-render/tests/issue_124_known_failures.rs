//! Issue 124: the realism demo fails some of its own checks. Those failures are recorded with
//! their reason (`realism_demo::KNOWN_ISSUES`), a report tells them from a new failure, and the
//! table in `docs/ARCHITECTURE.md` lists the same ones. CPU only; the GPU run is in
//! `r56b_demo_gpu.rs`.

use manifold_render::realism_demo::{
    CheckOutcome, CheckStatus, DemoRunReport, FailedPart, KNOWN_ISSUES, KNOWN_ISSUES_MEASURED_ON, KnownIn, known_issue,
};

fn check(id: u32, status: CheckStatus) -> CheckOutcome {
    CheckOutcome { id, name: format!("check {id}"), status, summary: format!("summary {id}") }
}

/// A report whose checks `failed` have status `Fail` (the rest pass), with `parts` as the failed
/// measurements.
fn report(reduced: bool, failed: &[u32], parts: &[(u32, &str)]) -> DemoRunReport {
    DemoRunReport {
        adapter_name: "test adapter".into(),
        adapter_backend: "Vulkan".into(),
        set: "budget".into(),
        reduced,
        reference_spp: 64,
        compile_stylised_ms: 1.0,
        compile_physical_ms: 2.0,
        timings: Vec::new(),
        memory_total_bytes: 0,
        memory_entries: 0,
        p8_cpu_build_median_ms: 0.0,
        p8_cpu_build_p90_ms: 0.0,
        density_unique_tris: 0,
        density_pool_revision_stable: true,
        density_variant_count: 0,
        checks: (1..=16)
            .map(|id| check(id, if failed.contains(&id) { CheckStatus::Fail } else { CheckStatus::Pass }))
            .collect(),
        failed_parts: parts.iter().map(|&(id, part)| FailedPart::new(id, part, reduced)).collect(),
        written_files: Vec::new(),
    }
}

#[test]
fn the_table_is_well_formed() {
    assert!(!KNOWN_ISSUES.is_empty());
    assert!(KNOWN_ISSUES_MEASURED_ON.contains("2026"));
    for (i, k) in KNOWN_ISSUES.iter().enumerate() {
        assert!((1..=16).contains(&k.check), "{k:?}");
        assert!(!k.part.is_empty() && k.reason.len() > 40, "a known issue says what was measured: {k:?}");
        assert!(k.reason.contains('%') || k.reason.contains("limit"), "{k:?}");
        for other in &KNOWN_ISSUES[i + 1..] {
            assert!(!(other.check == k.check && other.part == k.part), "two entries for check {} {}", k.check, k.part);
        }
    }
}

#[test]
fn known_issues_are_looked_up_per_profile() {
    // The four checks of the report (3, 4, 5 and 8 with `--reduced`).
    assert!(known_issue(3, "p2", true).is_some());
    assert!(known_issue(4, "p2", true).is_some());
    assert!(known_issue(5, "all", true).is_some());
    // Check 8's reduced failure was a measurement artefact and is fixed, not recorded.
    assert!(known_issue(8, "p1_upscale", true).is_none());
    assert!(known_issue(8, "p1_upscale", false).is_none());
    // Full-profile-only entries do not excuse a reduced run, and the other way round.
    for k in KNOWN_ISSUES {
        assert_eq!(known_issue(k.check, k.part, true).is_some(), k.profile != KnownIn::Full, "{k:?}");
        assert_eq!(known_issue(k.check, k.part, false).is_some(), k.profile != KnownIn::Reduced, "{k:?}");
    }
    // A different measurement of the same check is not covered.
    assert!(known_issue(3, "p5", true).is_none());
    assert!(known_issue(4, "p5", false).is_none());
    assert!(known_issue(2, "all", true).is_none());
}

#[test]
fn a_report_separates_known_from_unexpected_failures() {
    let clean = report(true, &[], &[]);
    assert_eq!((clean.failed_checks(), clean.unexpected_failures()), (0, 0));
    assert_eq!(clean.failure_summary(), "0 of 16 checks failed");
    assert!(!clean.to_markdown().contains("Failed measurements"));

    // What an RTX 5060 Ti reported for `--reduced`, minus the fixed check 8.
    let known = report(true, &[3, 4, 5], &[(3, "p2"), (4, "p2"), (4, "p9_contact"), (5, "all")]);
    assert_eq!((known.failed_checks(), known.unexpected_failures()), (3, 0));
    assert!(known.is_known_failure(3) && known.is_known_failure(4) && known.is_known_failure(5));
    assert!(!known.is_known_failure(2), "a passing check is not a known failure");
    assert_eq!(known.failure_summary(), "3 of 16 checks failed (3 known, 0 unexpected)");
    let md = known.to_markdown();
    assert!(md.contains("| 3 | check 3 | **FAIL** (known) | summary 3 |"), "{md}");
    assert!(md.contains("| 2 | check 2 | **PASS** | summary 2 |"), "{md}");
    assert!(md.contains("**Result**: 3 of 16 checks failed (3 known, 0 unexpected)."), "{md}");
    assert!(md.contains("- Check 4 `p9_contact`: known issue: P9 contact box"), "{md}");
    assert!(!md.contains("**unexpected**"), "{md}");

    // One more measurement of a known-failing check fails: the check is no longer excused.
    let worse = report(true, &[3, 4, 5], &[(3, "p2"), (3, "p5"), (4, "p2"), (5, "all")]);
    assert!(!worse.is_known_failure(3));
    assert_eq!(worse.unexpected_failures(), 1);
    assert_eq!(worse.failure_summary(), "3 of 16 checks failed (2 known, 1 unexpected)");
    let md = worse.to_markdown();
    assert!(md.contains("| 3 | check 3 | **FAIL** | summary 3 |"), "{md}");
    assert!(md.contains("- Check 3 `p5`: **unexpected**"), "{md}");

    // A check nobody recorded, and a failed check with no measurement named, are unexpected.
    let new = report(true, &[6, 12], &[(6, "all")]);
    assert_eq!(new.unexpected_failures(), 2);
    // A full-profile known issue does not excuse the reduced profile.
    assert_eq!(report(true, &[7], &[(7, "all")]).unexpected_failures(), 1);
    assert_eq!(report(false, &[7], &[(7, "all")]).unexpected_failures(), 0);
}

/// `docs/ARCHITECTURE.md` documents every known issue, and no other.
#[test]
fn the_documentation_lists_the_same_known_issues() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/ARCHITECTURE.md");
    let doc = std::fs::read_to_string(&path).expect("docs/ARCHITECTURE.md");
    let section = doc.split("### Realism demo checks").nth(1).expect("the 'Realism demo checks' section");
    let section = section.split("\n## ").next().unwrap();
    assert!(section.contains(KNOWN_ISSUES_MEASURED_ON), "the section says where and when it was measured");
    let rows: Vec<&str> = section.lines().filter(|l| l.starts_with("| ") && l.contains("known issue")).collect();
    for k in KNOWN_ISSUES {
        let cell = format!("`{}`", k.part);
        let profile = match k.profile {
            KnownIn::Both => "full and reduced",
            KnownIn::Full => "full only",
            KnownIn::Reduced => "reduced only",
        };
        assert!(
            rows.iter().any(|r| r.starts_with(&format!("| {} |", k.check)) && r.contains(&cell) && r.contains(profile)),
            "docs/ARCHITECTURE.md has no known-issue row for check {} {cell} ({profile})",
            k.check
        );
    }
    assert_eq!(rows.len(), KNOWN_ISSUES.len(), "a documented known issue is not in KNOWN_ISSUES: {rows:#?}");
}
