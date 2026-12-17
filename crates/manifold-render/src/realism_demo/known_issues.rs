//! Checks of the realism demo that are known to fail, and why (issue 124).
//!
//! A check with several measurements fails when any of them misses its limit; each missed
//! measurement is a [`FailedPart`]. [`KNOWN_ISSUES`] lists the ones that were measured failing
//! and are open renderer work, so a report can tell them from a new failure
//! (`DemoRunReport::unexpected_failures`). The table is documented in `docs/ARCHITECTURE.md`
//! ("Realism demo checks"); change both together, and only from a measured run.

use serde::Serialize;

/// Which profile of the demo a [`KnownIssue`] was measured in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KnownIn {
    /// `--reduced` (`KitProfile::Quick`) only.
    Reduced,
    /// The full profile only.
    Full,
    /// Both profiles.
    Both,
}

impl KnownIn {
    fn covers(self, reduced: bool) -> bool {
        match self {
            Self::Reduced => reduced,
            Self::Full => !reduced,
            Self::Both => true,
        }
    }
}

/// One measurement that is known to miss its limit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KnownIssue {
    /// Check number (`1..=16`).
    pub check: u32,
    /// The measurement inside the check ([`FailedPart::part`]).
    pub part: &'static str,
    pub profile: KnownIn,
    /// What was measured against which limit, and what it means.
    pub reason: &'static str,
}

/// Where and when [`KNOWN_ISSUES`] was measured.
pub const KNOWN_ISSUES_MEASURED_ON: &str = "NVIDIA GeForce RTX 5060 Ti, Vulkan, 2026-12-16";

/// The measurements known to fail (measured with the budget set in both profiles and with
/// `--set all` in the reduced one). Each fails at the full profile's settings, or only there, so
/// it is renderer work and not a shortcut of `--reduced`.
pub const KNOWN_ISSUES: &[KnownIssue] = &[
    KnownIssue {
        check: 3,
        part: "p2",
        profile: KnownIn::Both,
        reason: "P2 (interior lit through a window and a portal): the per-pixel variation of a still image is within the 3 % median limit (2.0 % full, 2.1 % reduced) but its 95th percentile is 15.7 % full and 23.3 % reduced against a 10 % limit",
    },
    KnownIssue {
        check: 4,
        part: "p2",
        profile: KnownIn::Both,
        reason: "P2 against the CPU path-traced reference: mean relative error 32.5 % full (1,024 spp reference) and 45.8 % reduced (64 spp reference, itself noisy) against a 10 % limit (the window region's mean is within its 15 % limit at full settings, 4.3 %, and just over it reduced, 15.7 %)",
    },
    KnownIssue {
        check: 4,
        part: "p9_contact",
        profile: KnownIn::Both,
        reason: "P9 contact box: the under-box to open-floor brightness ratio is 16.4 % full and 27.3 % reduced from the reference's against a 15 % limit",
    },
    KnownIssue {
        check: 5,
        part: "all",
        profile: KnownIn::Both,
        reason: "auto-exposure brings the exterior (P1) and the interior (P2) to mean display luminances 21.9 % apart at full settings and 32.2 % apart reduced, against a 15 % limit; the interior comes out brighter",
    },
    KnownIssue {
        check: 7,
        part: "all",
        profile: KnownIn::Full,
        reason: "P1 ground at full settings: autocorrelation 0.288 at a lag of 5.5 cells against a 0.20 limit (0.154 with the reduced kit)",
    },
    KnownIssue {
        check: 8,
        part: "p3_hf",
        profile: KnownIn::Full,
        reason: "P3 brick wall at a grazing angle, full settings: the GPU image keeps 0.695 of the reference's high-frequency energy against a 0.85 limit (1.215 with the reduced kit)",
    },
];

/// The known issue for measurement `part` of check `check` in the given profile, if any.
pub fn known_issue(check: u32, part: &str, reduced: bool) -> Option<&'static KnownIssue> {
    KNOWN_ISSUES.iter().find(|k| k.check == check && k.part == part && k.profile.covers(reduced))
}

/// One measurement of a failed check that missed its limit.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct FailedPart {
    /// Check number (`1..=16`).
    pub check: u32,
    /// Which measurement: a pose name (`"p2"`, `"p9_contact"`), a named measurement
    /// (`"p6_reproj"`, `"p3_hf"`, `"p1_upscale"`), or `"all"` for a check with one measurement.
    pub part: String,
    /// Why this failure is expected ([`KnownIssue::reason`]); `None` for a failure nobody has
    /// recorded, which is a regression or a difference of this machine.
    pub known_issue: Option<String>,
}

impl FailedPart {
    /// `part` of `check` failed in the given profile; looks up whether that is known.
    pub fn new(check: u32, part: &str, reduced: bool) -> Self {
        Self {
            check,
            part: part.to_string(),
            known_issue: known_issue(check, part, reduced).map(|k| k.reason.to_string()),
        }
    }
}
