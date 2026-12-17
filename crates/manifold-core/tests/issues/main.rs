//! The issue regression tests of `manifold-core` (`issue_<n>_<slug>.rs`, one module per issue test) in
//! one test binary. `cargo fmt` hands every test target's root file to rustfmt on one command
//! line, and Windows caps a command line at 32,767 characters, so new issue tests are added here
//! as modules rather than as test targets of their own.

mod issue_100_floor_lines;
mod issue_100_floor_splat;
mod issue_100_height_blend;
mod issue_100_slot_seam;
mod issue_102_soft_daylight;
mod issue_104_preset_sky_notes;
mod issue_105_sky_night_settings;
mod issue_106_cloud_settings;
mod issue_109_dynamic_light_def;
mod issue_118_physical_post;
mod issue_119_height_fog_density;
mod issue_126_twist_wedge;
mod issue_126_wedge_shadow_rays;
mod issue_127_riser_material;
mod issue_128_ceil_heights;
mod issue_131_water_surface;
mod issue_172_rng_distributions;
mod issue_172_rng_tiny_rate;
mod issue_87_nav;
mod issue_87_nav_thin_obstacles;
mod issue_87_path_follower;
mod issue_93_stylised_sky_runout;
mod issue_94_sky_lid;
