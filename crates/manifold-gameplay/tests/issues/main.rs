//! The issue regression tests of `manifold-gameplay` (`issue_<n>_<slug>.rs`, one module per issue test) in
//! one test binary. `cargo fmt` hands every test target's root file to rustfmt on one command
//! line, and Windows caps a command line at 32,767 characters, so new issue tests are added here
//! as modules rather than as test targets of their own.

mod issue_105_replace_world_keeps_sky_assets;
mod issue_108_flashlight_settings;
mod issue_109_dynamic_light_units;
mod issue_110_actor_emits_light;
mod issue_119_session_shading;
mod issue_121_session_backdrop;
mod issue_150_attached_view_models;
mod issue_163_lod_selection;
mod issue_164_ambient_hum;
mod issue_164_hum_level_manager;
mod issue_167_session_compressed_sound;
mod issue_168_palette_event_range;
mod issue_168_session_sound_options;
mod issue_85_static_body_step_time;
mod issue_86_npc_bodies;
mod issue_86_npc_long_frames;
mod issue_87_low_npc_barricade;
mod issue_87_session_find_path;
mod issue_88_kick_across_link;
mod issue_89_damage_player;
mod issue_89_damage_values;
mod issue_89_hurt_flash_ends;
mod issue_90_death_flag;
mod issue_90_stalker_down_player;
mod issue_91_battery_drain;
mod issue_92_game_prompt;
mod issue_97_mesh_tint;
mod issue_98_extra_mesh_cull_handles;
