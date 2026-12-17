//! The clip counts the docs and doc comments quote (#171): the built-in catalog has 65 entries,
//! 49 SFX / ambience clips and 16 music tracks. A change to the catalog fails here, so the
//! numbers in `docs/AUDIO.md`, `README.md`, `AGENTS.md` and the doc comments get updated with it.

use manifold_audio::{AudioBus, AudioCenter, builtin_audio_catalog_entries, builtin_music_track_specs};

#[test]
fn the_builtin_catalog_is_49_sfx_and_ambience_clips_plus_16_music_tracks() {
    let entries = builtin_audio_catalog_entries();
    let music = entries.iter().filter(|e| e.bus == AudioBus::Music).count();
    assert_eq!(entries.len(), 65);
    assert_eq!(music, 16);
    assert_eq!(entries.len() - music, 49);
    assert_eq!(builtin_music_track_specs().len(), 16);
    // `AudioCenter::new` registers that catalog as metadata only; `builtin_starter` adds the
    // audio of the 16 music tracks (the SFX clips come from the baked `assets/audio/*.wav`).
    let bare = AudioCenter::new(8_000).inspect();
    assert_eq!((bare.registered_assets, bare.loaded_pcm_clips), (65, 0));
    let starter = AudioCenter::builtin_starter(8_000).inspect();
    assert_eq!((starter.registered_assets, starter.loaded_pcm_clips), (65, 16));
    // The ids the docs name: 0-47 and 116 for SFX / ambience, 100-115 for music.
    for e in &entries {
        let id = e.clip_id;
        let in_range = if e.bus == AudioBus::Music { (100..=115).contains(&id) } else { id <= 47 || id == 116 };
        assert!(in_range, "{} has id {id}", e.id);
    }
}
