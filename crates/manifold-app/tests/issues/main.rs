//! The issue regression tests of `manifold-app` (`issue_<n>_<slug>.rs`, one module per issue test) in
//! one test binary. `cargo fmt` hands every test target's root file to rustfmt on one command
//! line, and Windows caps a command line at 32,767 characters, so new issue tests are added here
//! as modules rather than as test targets of their own.

mod issue_117_dynamic_resolution;
mod issue_117_dynres_heights;
mod issue_118_sharpness_order;
mod issue_123_flags_documented;
mod issue_169_export_game_audio;
