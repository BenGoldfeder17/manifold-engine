//! The issue regression tests of `manifold-ui` (`issue_<n>_<slug>.rs`, one module per issue test) in
//! one test binary. `cargo fmt` hands every test target's root file to rustfmt on one command
//! line, and Windows caps a command line at 32,767 characters, so new issue tests are added here
//! as modules rather than as test targets of their own.

mod issue_89_hurt_indicator;
