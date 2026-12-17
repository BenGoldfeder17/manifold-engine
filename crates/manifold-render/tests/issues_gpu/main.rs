//! manifold-render's issue regression tests that use the GPU (and the CPU tests that share their
//! files), one module per test file, in a single test target: every target's root file goes on the
//! one command line `cargo fmt` passes to rustfmt, which on Windows may not exceed 32,767
//! characters. Every test takes [`gpu_lock`] first, so the tests of this binary run one at a time.
//! The lock covers only this binary: the older GPU test files directly under `tests/` have no
//! lock and run their tests on parallel threads.

use std::sync::{Mutex, MutexGuard};

/// Shared with the separate foliage test targets.
#[path = "../foliage_scene/mod.rs"]
mod foliage_scene;
mod issue_113_scene;

mod issue_100_floor_lines_gpu;
mod issue_100_floor_splat_gpu;
mod issue_100_height_blend_gpu;
mod issue_101_natural_ground_gpu;
mod issue_102_rough_metal;
mod issue_102_rough_metal_noise;
mod issue_103_sky_background;
mod issue_104_physical_sky_defaults;
mod issue_104_sky_notes_once_per_kind;
mod issue_105_moon_night;
mod issue_106_physical_clouds;
mod issue_108_flashlight_gpu;
mod issue_109_light_units;
mod issue_110_emits_light_gpu;
mod issue_112_stacked_thin_cards;
mod issue_113_ray_features;
mod issue_114_glass_and_open_edge;
mod issue_114_low_sky_reflection;
mod issue_115_mesh_cost;
mod issue_115_probe_budget;
mod issue_115_probe_interval_runtime;
mod issue_116_sun_shadow_reach;
mod issue_119_dual_shading;
mod issue_120_fog_shafts;
mod issue_122_view_model_light_clamp;
mod issue_123_blocking_gpu_timer;
mod issue_125_cell_tlas;
mod issue_125_cell_tlas_frames;
mod issue_126_twist_risers;
mod issue_126_wedge_sun_shadows;
mod issue_129_triplanar_gpu;
mod issue_129_triplanar_riser_gpu;
mod issue_130_override_tiling_scroll_hue_gpu;
mod issue_131_water_gpu;
mod issue_131_water_reflection_gpu;
mod issue_135_many_large_layers_gpu;
mod issue_144_double_sided_probes;
mod issue_144_subsurface_gpu;
mod issue_148_shared_micromaps_gpu;
mod issue_149_shared_layers_gpu;
mod issue_150_view_model_probe_light;
mod issue_151_material_override;
mod issue_153_material_table_gpu;
mod issue_154_glass_shadow_colour;
mod issue_154_vertex_colour_gpu;
mod issue_156_sheet_energy;
mod issue_156_sheet_paths;
mod issue_156_translucent_cloth;
mod issue_157_rough_glass;
mod issue_158_line_gpu;
mod issue_158_thin_wire;
mod issue_161_clipped_bvh_gpu;
mod issue_161_ordered_bvh_gpu;
mod issue_162_secondary_only_gpu;
mod issue_93_stylised_secondary_runout;
mod issue_93_stylised_sky_range;
mod issue_94_sky_lid_gpu;
mod issue_95_rigid_refit_render;
mod issue_97_instance_tint_gpu;
mod issue_97_opacity_tsr;

static GPU: Mutex<()> = Mutex::new(());

/// Hold the GPU for one test. A test that panics while holding it does not poison it for the rest.
pub fn gpu_lock() -> MutexGuard<'static, ()> {
    GPU.lock().unwrap_or_else(|e| e.into_inner())
}
