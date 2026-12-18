//! manifold-render's issue regression tests that need no GPU, one module per test file, in a
//! single test target: every target's root file goes on the one command line `cargo fmt` passes to
//! rustfmt, which on Windows may not exceed 32,767 characters.

mod issue_100_reference_splat;
mod issue_107_twilight;
mod issue_109_spot_lumens;
mod issue_113_quality_cycle;
mod issue_118_sharpening_switch;
mod issue_124_known_failures;
mod issue_124_no_roadmap_citations;
mod issue_129_single_sample_projection;
mod issue_130_slot_tiles_cpu;
mod issue_144_subsurface_energy_limit;
