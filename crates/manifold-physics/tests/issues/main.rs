//! The issue regression tests of `manifold-physics` (`issue_<n>_<slug>.rs`, one module per issue test) in
//! one test binary. `cargo fmt` hands every test target's root file to rustfmt on one command
//! line, and Windows caps a command line at 32,767 characters, so new issue tests are added here
//! as modules rather than as test targets of their own.

mod issue_85_broadphase;
mod issue_86_npc_bodies;
mod issue_86_npc_sweep;
mod issue_87_nav_blocker;
mod issue_88_body_queries;
mod issue_88_one_way_ghosts;
mod issue_88_precise_body_rays;
mod issue_88_query_bounds;
mod issue_88_ray_body_chart;
