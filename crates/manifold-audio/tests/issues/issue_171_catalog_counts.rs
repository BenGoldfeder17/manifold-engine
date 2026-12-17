//! The clip counts the docs and doc comments quote (#171): the built-in catalog has 65 entries,
//! 49 SFX / ambience clips and 16 music tracks. A change to the catalog fails here, so the
//! numbers in `docs/AUDIO.md`, `README.md`, `AGENTS.md` and the doc comments get updated with it,
//! and the sizes those texts quote are checked against it. The Rust snippets of
//! `docs/AUDIO.md` are checked for the missing-import mistake the issue found.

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

const AUDIO_MD: &str = include_str!("../../../../docs/AUDIO.md");

#[test]
fn every_catalog_size_the_docs_quote_is_the_catalogs() {
    // The issue found a "28-entry catalog" in a doc comment.
    let n = builtin_audio_catalog_entries().len();
    let texts = [
        ("docs/AUDIO.md", AUDIO_MD),
        ("AGENTS.md", include_str!("../../../../AGENTS.md")),
        ("README.md", include_str!("../../../../README.md")),
        ("src/lib.rs", include_str!("../../src/lib.rs")),
        ("src/center.rs", include_str!("../../src/center.rs")),
    ];
    let mut quoted = 0;
    for (file, text) in texts {
        for phrase in ["-entry catalog", " entries, the", " built-in clips", " clips: "] {
            for (at, _) in text.match_indices(phrase) {
                let digits: String = text[..at].chars().rev().take_while(char::is_ascii_digit).collect();
                if let Ok(said) = digits.chars().rev().collect::<String>().parse::<usize>() {
                    assert_eq!(said, n, "{file} says \"{said}{phrase}\"");
                    quoted += 1;
                }
            }
        }
    }
    assert!(quoted >= 4, "{quoted} quotes found");
}

/// Engine types the snippets of docs/AUDIO.md name.
const ENGINE_TYPES: [&str; 17] = [
    "AmbientHum",
    "AudioBus",
    "AudioCenter",
    "AudioClip",
    "AudioCommand",
    "AudioEmitterDef",
    "AudioEngine",
    "AudioLoopOptions",
    "EmitterFrame",
    "ExportSounds",
    "GameSession",
    "LevelManager",
    "ManifoldGame",
    "OutputLimiter",
    "PositionalSfx",
    "SoundOptions",
    "VorbisClip",
];

#[test]
fn every_rust_snippet_in_the_audio_guide_imports_the_engine_types_it_names() {
    // The issue found a snippet that used `AudioEmitterDef` without importing it, so it did not
    // compile when copied. Each ```rust block must stand on its own: an engine type it names
    // (`Type::`, `Type {` or `Type(`) is imported by a `use` line of that block or written as a
    // path (`manifold_audio::Type`).
    let mut blocks: Vec<(usize, Vec<&str>)> = Vec::new();
    let mut open: Option<(usize, Vec<&str>)> = None;
    for (i, line) in AUDIO_MD.lines().enumerate() {
        let t = line.trim();
        match &mut open {
            None if t == "```rust" => open = Some((i + 1, Vec::new())),
            Some(_) if t == "```" => blocks.push(open.take().unwrap()),
            Some((_, code)) => code.push(t),
            None => {}
        }
    }
    assert!(blocks.len() >= 7, "{} rust blocks", blocks.len());
    let mut missing = Vec::new();
    for (line, code) in &blocks {
        let imports: String = code.iter().filter(|l| l.starts_with("use ")).copied().collect();
        for name in ENGINE_TYPES {
            let used_bare = code.iter().filter(|l| !l.starts_with("use ")).any(|l| {
                let l = l.split("//").next().unwrap_or("");
                l.match_indices(name).any(|(at, _)| {
                    let before = l[..at].chars().next_back();
                    let after = l[at + name.len()..].trim_start();
                    !before.is_some_and(|c| c.is_alphanumeric() || c == '_' || c == ':')
                        && (after.starts_with("::") || after.starts_with('{') || after.starts_with('('))
                })
            });
            let imported = imports.split(|c: char| !(c.is_alphanumeric() || c == '_')).any(|w| w == name);
            if used_bare && !imported {
                missing.push(format!("docs/AUDIO.md block at line {line}: `{name}` is not imported"));
            }
        }
    }
    assert!(missing.is_empty(), "{missing:#?}");
}
