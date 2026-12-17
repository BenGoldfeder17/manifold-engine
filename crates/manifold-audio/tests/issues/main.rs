//! The issue tests of `manifold-audio`, one module per issue file, in one test binary (each file
//! used to be a test target of its own). Run one file's tests with
//! `cargo test -p manifold-audio --test issues -- issue_167_compressed_clips::`.

mod ogg_pages;

mod issue_164_engine_hum;
mod issue_165_limiter;
mod issue_166_resample;
mod issue_167_compressed_clips;
mod issue_167_mono_clip;
mod issue_168_sound_options;
mod issue_169_export_sounds;
mod issue_170_offline_hum;
mod issue_171_catalog_counts;
mod issue_173_ogg_granule_trim;
mod issue_174_ogg_bad_packet;
mod issue_174_ogg_empty_packets;
mod issue_174_ogg_hostile_headers;
mod issue_174_ogg_hostile_packets;
