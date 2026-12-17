//! Issue 124: the realism demo fails some of its own checks. Those failures are recorded with
//! their reason and the value measured (`realism_demo::KNOWN_ISSUES`), a report tells them from a
//! new failure or a known one that got worse, and the table in `docs/ARCHITECTURE.md` lists the
//! same ones with the same numbers. CPU only; the GPU run is in `r56b_demo_gpu.rs`.

use manifold_render::realism_demo::{
    CheckOutcome, CheckStatus, DemoRunReport, FailedPart, KNOWN_ISSUES, KNOWN_ISSUES_MEASURED_ON, KnownIn, known_issue,
};

fn check(id: u32, status: CheckStatus) -> CheckOutcome {
    CheckOutcome { id, name: format!("check {id}"), status, summary: format!("summary {id}") }
}

/// A report whose checks `failed` have status `Fail` (the rest pass), with `parts` as the failed
/// measurements: `(check, part, value)`. A value is measured against the known issue's limit (0.05
/// for a measurement with none); no value gives `FailedPart::new`.
fn report(reduced: bool, failed: &[u32], parts: &[(u32, &str, Option<f64>)]) -> DemoRunReport {
    let limit = |id: u32, part: &str| known_issue(id, part, reduced).map_or(0.05, |k| k.limit);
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
        failed_parts: parts
            .iter()
            .map(|&(id, part, value)| match value {
                Some(v) => FailedPart::measured(id, part, v, limit(id, part), reduced),
                None => FailedPart::new(id, part, reduced),
            })
            .collect(),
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
        for other in &KNOWN_ISSUES[i + 1..] {
            let overlap = other.profile == k.profile || other.profile == KnownIn::Both || k.profile == KnownIn::Both;
            assert!(
                !(other.check == k.check && other.part == k.part && overlap),
                "two entries for check {} {} in one profile",
                k.check,
                k.part
            );
        }
        // The recorded value misses the limit, and the envelope reaches about a quarter further.
        assert!(k.limit.is_finite() && k.measured.is_finite() && k.known_up_to.is_finite(), "{k:?}");
        assert_ne!(k.measured, k.limit, "{k:?}");
        let smaller_is_worse = k.measured < k.limit;
        let worse = if smaller_is_worse { k.measured / k.known_up_to } else { k.known_up_to / k.measured };
        assert!((1.2..=1.35).contains(&worse), "{k:?}: known_up_to is {worse:.3} x the measured value");
        assert!(k.covers(k.measured) && k.covers(k.known_up_to), "{k:?}");
        let past = k.known_up_to + (k.known_up_to - k.limit) * 0.01;
        assert!(!k.covers(past), "{k:?}: {past} is past the envelope");
        assert!(!k.covers(f64::NAN), "{k:?}");
    }
}

#[test]
fn known_issues_are_looked_up_per_profile() {
    // What the issue reported for `--reduced` (checks 3, 4 and 5; check 8 was a measurement
    // artefact and is fixed, not recorded).
    assert!(known_issue(3, "p2_p95", true).is_some());
    assert!(known_issue(4, "p2_mare", true).is_some());
    assert!(known_issue(4, "p9_contact", true).is_some());
    assert!(known_issue(5, "all", true).is_some());
    for part in ["p1_ssim", "p1_sky_overshoot"] {
        assert!(known_issue(8, part, true).is_none());
        assert!(known_issue(8, part, false).is_none());
    }
    // Full-profile-only entries do not excuse a reduced run, and the other way round.
    for k in KNOWN_ISSUES {
        let found_reduced = known_issue(k.check, k.part, true);
        let found_full = known_issue(k.check, k.part, false);
        match k.profile {
            KnownIn::Reduced => assert_eq!(found_reduced, Some(k), "{k:?}"),
            KnownIn::Full => assert_eq!(found_full, Some(k), "{k:?}"),
            KnownIn::Both => assert!(found_reduced == Some(k) && found_full == Some(k), "{k:?}"),
        }
    }
    assert!(known_issue(7, "all", true).is_none() && known_issue(7, "all", false).is_some());
    // A different measurement of the same check is not covered.
    assert!(known_issue(3, "p2_median", true).is_none());
    assert!(known_issue(3, "p5_p95", true).is_none());
    assert!(known_issue(4, "p5_mare", false).is_none());
    assert!(known_issue(2, "all", true).is_none());
}

#[test]
fn a_known_issue_that_gets_worse_is_unexpected() {
    let k = known_issue(4, "p2_mare", true).expect("reduced P2 MARE is known");
    assert!(FailedPart::measured(4, "p2_mare", k.measured, k.limit, true).known_issue.is_some());
    assert!(FailedPart::measured(4, "p2_mare", k.known_up_to, k.limit, true).known_issue.is_some());
    // P2's error doubles: still a failure of a known measurement, but not the known one.
    let worse = FailedPart::measured(4, "p2_mare", k.measured * 2.0, k.limit, true);
    assert_eq!(worse.known_issue, None);
    assert_eq!((worse.value, worse.limit), (Some(k.measured * 2.0), Some(k.limit)));
    assert_eq!(FailedPart::measured(4, "p2_mare", f64::NAN, k.limit, true).known_issue, None);

    // Where smaller is worse (high-frequency energy kept), the envelope goes down.
    let hf = known_issue(8, "p3_hf", false).expect("full P3 detail is known");
    assert!(hf.known_up_to < hf.measured && hf.measured < hf.limit, "{hf:?}");
    assert!(FailedPart::measured(8, "p3_hf", hf.measured, hf.limit, false).known_issue.is_some());
    assert!(FailedPart::measured(8, "p3_hf", hf.known_up_to - 0.05, hf.limit, false).known_issue.is_none());

    let r = report(true, &[4], &[(4, "p2_mare", Some(k.measured * 2.0))]);
    assert_eq!(r.unexpected_failures(), 1);
    let md = r.to_markdown();
    assert!(md.contains("- Check 4 `p2_mare` "), "{md}");
    assert!(md.contains("**unexpected**: a known issue that got worse"), "{md}");
}

#[test]
fn a_report_separates_known_from_unexpected_failures() {
    let clean = report(true, &[], &[]);
    assert_eq!((clean.failed_checks(), clean.unexpected_failures()), (0, 0));
    assert_eq!(clean.failure_summary(), "0 of 16 checks failed");
    let md = clean.to_markdown();
    assert!(!md.contains("Failed measurements"));
    assert!(md.contains("## Checks (1–16)") && md.contains("\"Realism demo checks\""), "{md}");
    assert!(!md.contains("ROADMAP"), "ROADMAP.md is not in the repository: {md}");

    // What an RTX 5060 Ti reported for `--reduced`, minus the fixed check 8.
    let rec = |id: u32, part: &'static str| (id, part, Some(known_issue(id, part, true).unwrap().measured));
    let known_parts: Vec<_> =
        KNOWN_ISSUES.iter().filter(|k| k.profile != KnownIn::Full).map(|k| rec(k.check, k.part)).collect();
    let known = report(true, &[3, 4, 5], &known_parts);
    assert_eq!((known.failed_checks(), known.unexpected_failures()), (3, 0));
    assert!(known.is_known_failure(3) && known.is_known_failure(4) && known.is_known_failure(5));
    assert!(!known.is_known_failure(2), "a passing check is not a known failure");
    assert_eq!(known.failure_summary(), "3 of 16 checks failed (3 known, 0 unexpected)");
    let md = known.to_markdown();
    assert!(md.contains("| 3 | check 3 | **FAIL** (known) | summary 3 |"), "{md}");
    assert!(md.contains("| 2 | check 2 | **PASS** | summary 2 |"), "{md}");
    assert!(md.contains("**Result**: 3 of 16 checks failed (3 known, 0 unexpected)."), "{md}");
    let contact = known_issue(4, "p9_contact", true).unwrap();
    let line = format!(
        "- Check 4 `p9_contact` {:.4} (limit {}): known issue (recorded {}, known up to {}): P9 contact box",
        contact.measured, contact.limit, contact.measured, contact.known_up_to
    );
    assert!(md.contains(&line), "{line}\n{md}");
    assert!(!md.contains("**unexpected**"), "{md}");

    // One more measurement of a known-failing check fails: the check is no longer excused.
    let worse =
        report(true, &[3, 4, 5], &[rec(3, "p2_p95"), (3, "p5_p95", Some(0.12)), rec(4, "p2_mare"), rec(5, "all")]);
    assert!(!worse.is_known_failure(3));
    assert_eq!(worse.unexpected_failures(), 1);
    assert_eq!(worse.failure_summary(), "3 of 16 checks failed (2 known, 1 unexpected)");
    let md = worse.to_markdown();
    assert!(md.contains("| 3 | check 3 | **FAIL** | summary 3 |"), "{md}");
    assert!(md.contains("- Check 3 `p5_p95` 0.1200 (limit 0.05): **unexpected**: not a recorded"), "{md}");

    // A check nobody recorded, and a failed check with no measurement named, are unexpected.
    let new = report(true, &[6, 12], &[(6, "all", Some(0.051))]);
    assert_eq!(new.unexpected_failures(), 2);
    // A full-profile known issue does not excuse the reduced profile.
    let full_only = known_issue(7, "all", false).unwrap().measured;
    assert_eq!(report(true, &[7], &[(7, "all", Some(full_only))]).unexpected_failures(), 1);
    assert_eq!(report(false, &[7], &[(7, "all", Some(full_only))]).unexpected_failures(), 0);
    // Without a value, a listed measurement is matched by name.
    assert_eq!(report(false, &[7], &[(7, "all", None)]).unexpected_failures(), 0);
}

/// The cells of a Markdown table row, trimmed (`| a | b |` gives `["a", "b"]`).
fn cells(row: &str) -> Vec<&str> {
    let inner = row.trim().trim_start_matches('|').trim_end_matches('|');
    inner.split('|').map(str::trim).collect()
}

/// `docs/ARCHITECTURE.md` documents every known issue with the same profile and numbers, and no
/// other.
#[test]
fn the_documentation_lists_the_same_known_issues() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/ARCHITECTURE.md");
    let doc = std::fs::read_to_string(&path).expect("docs/ARCHITECTURE.md");
    let section = doc.split("### Realism demo checks").nth(1).expect("the 'Realism demo checks' section");
    let section = section.split("\n## ").next().unwrap();
    assert!(section.contains(KNOWN_ISSUES_MEASURED_ON), "the section says where and when it was measured");
    let rows: Vec<Vec<&str>> =
        section.lines().filter(|l| l.starts_with("| ") && l.contains("known issue")).map(cells).collect();
    let num = |s: &str| s.parse::<f64>().unwrap_or(f64::NAN);
    for k in KNOWN_ISSUES {
        let part = format!("`{}`", k.part);
        let check = k.check.to_string();
        let row = rows.iter().find(|r| r.len() >= 7 && r[0] == check && r[1] == part && r[2] == k.profile.name());
        let Some(row) = row else {
            panic!("docs/ARCHITECTURE.md has no known-issue row for check {} {part} ({})", k.check, k.profile.name());
        };
        assert_eq!((num(row[3]), num(row[4]), num(row[5])), (k.limit, k.measured, k.known_up_to), "{row:?}");
    }
    assert_eq!(rows.len(), KNOWN_ISSUES.len(), "a documented known issue is not in KNOWN_ISSUES: {rows:#?}");
}
