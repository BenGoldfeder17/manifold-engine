//! Checks of the realism demo that are known to fail, and why (issue 124).
//!
//! A check with several measurements fails when any of them misses its limit; each missed
//! measurement is a [`FailedPart`], with the value measured when the check reports one.
//! [`KNOWN_ISSUES`] lists the ones that were measured failing and are open renderer work, each
//! with the value measured then and how much worse it may get ([`KnownIssue::known_up_to`]), so
//! a report can tell them from a new failure or a known one that got worse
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

    /// `reduced`, `full` or `both`, as in the table of `docs/ARCHITECTURE.md`.
    pub fn name(self) -> &'static str {
        match self {
            Self::Reduced => "reduced",
            Self::Full => "full",
            Self::Both => "both",
        }
    }
}

/// One measurement that is known to miss its limit.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct KnownIssue {
    /// Check number (`1..=16`).
    pub check: u32,
    /// The measurement inside the check ([`FailedPart::part`]).
    pub part: &'static str,
    pub profile: KnownIn,
    /// The check's limit for this measurement (a fraction for percentages: 0.10 is 10 %).
    pub limit: f64,
    /// What was measured when the issue was recorded ([`KNOWN_ISSUES_MEASURED_ON`]); the larger
    /// miss when the CLI run and the GPU test (`--set all`, 32 spp) differ.
    pub measured: f64,
    /// The furthest from [`Self::limit`] the measurement may go and still be this issue: about
    /// a quarter worse than [`Self::measured`] (`measured x 1.25`, or `/ 1.25` where smaller is
    /// worse, rounded to two decimals). A failure past it is unexpected, a known issue that got
    /// worse.
    pub known_up_to: f64,
    /// What the measurement is and what the failure means.
    pub reason: &'static str,
}

impl KnownIssue {
    /// Whether a measured `value` lies between [`Self::limit`] and [`Self::known_up_to`]
    /// (inclusive), that is, misses the limit no worse than recorded. NaN never does.
    pub fn covers(&self, value: f64) -> bool {
        let (lo, hi) = if self.known_up_to >= self.limit {
            (self.limit, self.known_up_to)
        } else {
            (self.known_up_to, self.limit)
        };
        (lo..=hi).contains(&value)
    }
}

/// Where and when [`KNOWN_ISSUES`] was measured: the adapter, the backend, the date and the
/// source tree (the commit whose renderer was measured).
pub const KNOWN_ISSUES_MEASURED_ON: &str = "NVIDIA GeForce RTX 5060 Ti, Vulkan, 2026-12-17, merged tree ee30ad4";

/// The measurements known to fail, per profile (measured with the budget set in both profiles
/// and with `--set all` in the reduced one). Each fails at the full profile's settings too, or
/// only there, so it is renderer work and not a shortcut of `--reduced`; the exception is
/// `p2_window`, which misses only against the noisy reduced reference.
#[rustfmt::skip]
pub const KNOWN_ISSUES: &[KnownIssue] = &[
    KnownIssue {
        check: 3, part: "p2_p95", profile: KnownIn::Reduced, limit: 0.10, measured: 0.234, known_up_to: 0.29,
        reason: "P2 (interior lit through a window and a portal): the 95th percentile of a still image's per-pixel variation over time; its median is within the 3 % limit",
    },
    KnownIssue {
        check: 3, part: "p2_p95", profile: KnownIn::Full, limit: 0.10, measured: 0.156, known_up_to: 0.20,
        reason: "P2 (interior lit through a window and a portal): the 95th percentile of a still image's per-pixel variation over time; its median is within the 3 % limit",
    },
    KnownIssue {
        check: 4, part: "p2_mare", profile: KnownIn::Reduced, limit: 0.10, measured: 0.468, known_up_to: 0.59,
        reason: "P2 against the CPU path-traced reference: mean relative error (the 32 and 64 spp references of --reduced are themselves noisy)",
    },
    KnownIssue {
        check: 4, part: "p2_mare", profile: KnownIn::Full, limit: 0.10, measured: 0.326, known_up_to: 0.41,
        reason: "P2 against the CPU path-traced reference (1,024 spp): mean relative error",
    },
    KnownIssue {
        check: 4, part: "p2_window", profile: KnownIn::Reduced, limit: 0.15, measured: 0.157, known_up_to: 0.20,
        reason: "P2 against the CPU path-traced reference: error of the window region's mean, just over its limit with the noisy reduced reference (within it at full settings)",
    },
    KnownIssue {
        check: 4, part: "p9_contact", profile: KnownIn::Reduced, limit: 0.15, measured: 0.291, known_up_to: 0.36,
        reason: "P9 contact box: how far the under-box to open-floor brightness ratio is from the reference's",
    },
    KnownIssue {
        check: 4, part: "p9_contact", profile: KnownIn::Full, limit: 0.15, measured: 0.163, known_up_to: 0.20,
        reason: "P9 contact box: how far the under-box to open-floor brightness ratio is from the reference's",
    },
    KnownIssue {
        check: 5, part: "all", profile: KnownIn::Reduced, limit: 0.15, measured: 0.322, known_up_to: 0.40,
        reason: "auto-exposure leaves the exterior (P1) and the interior (P2) this far apart in mean display luminance; the interior comes out brighter",
    },
    KnownIssue {
        check: 5, part: "all", profile: KnownIn::Full, limit: 0.15, measured: 0.221, known_up_to: 0.28,
        reason: "auto-exposure leaves the exterior (P1) and the interior (P2) this far apart in mean display luminance; the interior comes out brighter",
    },
    KnownIssue {
        check: 7, part: "all", profile: KnownIn::Full, limit: 0.20, measured: 0.310, known_up_to: 0.39,
        reason: "P1 ground with the full kit: largest autocorrelation over lags of 1 to 16 cells (at 5.5 cells); the reduced kit passes",
    },
    KnownIssue {
        check: 8, part: "p3_hf", profile: KnownIn::Full, limit: 0.85, measured: 0.737, known_up_to: 0.59,
        reason: "P3 brick wall at a grazing angle with the full kit: share of the reference's high-frequency energy the GPU image keeps (smaller is worse); the reduced kit passes",
    },
];

/// The known issue for measurement `part` of check `check` in the given profile, if any,
/// whatever the value ([`KnownIssue::covers`] says whether a value is still within it).
pub fn known_issue(check: u32, part: &str, reduced: bool) -> Option<&'static KnownIssue> {
    KNOWN_ISSUES.iter().find(|k| k.check == check && k.part == part && k.profile.covers(reduced))
}

/// One measurement of a failed check that missed its limit.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[non_exhaustive]
pub struct FailedPart {
    /// Check number (`1..=16`).
    pub check: u32,
    /// Which measurement: a pose and what was measured (`"p2_p95"`, `"p2_mare"`,
    /// `"p1_sky_overshoot"`), a pose for a check with one measurement per pose
    /// (`"p9_contact"`), or `"all"` for a check with one measurement.
    pub part: String,
    /// The measured value (a fraction for percentages), when the check reports one.
    pub value: Option<f64>,
    /// The limit [`Self::value`] missed.
    pub limit: Option<f64>,
    /// Why this failure is expected ([`KnownIssue::reason`]); `None` for a failure nobody has
    /// recorded, or a known one measured worse than [`KnownIssue::known_up_to`]: a regression or
    /// a difference of this machine.
    pub known_issue: Option<String>,
}

impl FailedPart {
    /// `part` of `check` failed in the given profile, with no value: known when it is listed for
    /// the profile.
    pub fn new(check: u32, part: &str, reduced: bool) -> Self {
        Self {
            check,
            part: part.to_string(),
            value: None,
            limit: None,
            known_issue: known_issue(check, part, reduced).map(|k| k.reason.to_string()),
        }
    }

    /// `part` of `check` measured `value` against `limit` in the given profile: known when it is
    /// listed for the profile and `value` is no worse than the listed
    /// [`KnownIssue::known_up_to`].
    pub fn measured(check: u32, part: &str, value: f64, limit: f64, reduced: bool) -> Self {
        Self {
            check,
            part: part.to_string(),
            value: Some(value),
            limit: Some(limit),
            known_issue: known_issue(check, part, reduced).filter(|k| k.covers(value)).map(|k| k.reason.to_string()),
        }
    }
}
