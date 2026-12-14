//! Issue 57: the Audio Center loads from an ordered list of assets folders (a game's own folder
//! before the engine's). Earlier folders win; every sound only a later folder has is still there.

use manifold_audio::{AudioAssetEntry, AudioBus, AudioCenter, AudioCenterCatalog, encode_wav_pcm16};
use std::fs;
use std::path::{Path, PathBuf};

const SR: u32 = 22_050;

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("manifold_issue57_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// A mono tone of `secs` seconds at `rel` under `dir`; tests tell files apart by length.
fn write_tone(dir: &Path, rel: &str, secs: f32) {
    let path = dir.join(rel);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    let n = (secs * SR as f32) as usize;
    let samples: Vec<f32> =
        (0..n).map(|i| (i as f32 / SR as f32 * 440.0 * std::f32::consts::TAU).sin() * 0.5).collect();
    fs::write(path, encode_wav_pcm16(&samples, SR, 1)).unwrap();
}

/// A catalog entry built from the default catalog's first entry (no struct literal).
fn entry(slug: &str, clip_id: u16, path: &str) -> AudioAssetEntry {
    let mut e = AudioCenterCatalog::default().entries[0].clone();
    e.id = slug.into();
    e.clip_id = clip_id;
    e.path = path.into();
    e.bus = AudioBus::Sfx;
    e.default_gain = 0.8;
    e
}

fn write_catalog(dir: &Path, master: f32, entries: Vec<AudioAssetEntry>) {
    let cat = AudioCenterCatalog { master_volume: master, entries, ..Default::default() };
    fs::create_dir_all(dir.join("audio")).unwrap();
    fs::write(dir.join("audio/audio_center.toml"), toml::to_string(&cat).unwrap()).unwrap();
}

fn secs(ac: &AudioCenter, slug: &str) -> f64 {
    ac.clip_duration_secs(slug).unwrap_or_else(|| panic!("'{slug}' has no audio"))
}

#[test]
fn game_folder_overrides_and_engine_folder_fills_in() {
    let root = temp_dir("fill");
    let (game, engine) = (root.join("game"), root.join("engine"));
    write_tone(&engine, "audio/a.wav", 0.5);
    write_tone(&engine, "audio/b.wav", 0.3);
    write_tone(&game, "audio/a.wav", 0.2);
    let ac = AudioCenter::load_from_dirs(&[game.clone(), engine.clone()], SR);
    let _ = fs::remove_dir_all(&root);

    assert!((secs(&ac, "a") - 0.2).abs() < 0.01, "a comes from the game folder");
    assert!((secs(&ac, "b") - 0.3).abs() < 0.01, "b comes from the engine folder");
    // The engine's a.wav is a later folder's file of the same stem: skipped silently.
    assert!(ac.load_errors().is_empty(), "{:?}", ac.load_errors());
}

#[test]
fn catalogs_are_merged() {
    let root = temp_dir("merge");
    let (game, engine) = (root.join("game"), root.join("engine"));
    write_tone(&engine, "audio/e1.wav", 0.4);
    write_tone(&engine, "audio/e2.wav", 0.5);
    write_tone(&engine, "audio/e3.wav", 0.6);
    write_tone(&game, "audio/g1.wav", 0.25);
    write_catalog(
        &engine,
        0.9,
        vec![
            entry("e1", 300, "audio/e1.wav"),
            entry("e2", 301, "audio/e2.wav"),
            entry("e3", 302, "audio/e3.wav"),
        ],
    );
    let mut e1 = entry("e1", 300, "audio/e1.wav");
    e1.bus = AudioBus::Ui;
    e1.default_gain = 0.33;
    // A new slug that reuses the clip id of the engine's e3.
    write_catalog(&game, 0.5, vec![e1, entry("g1", 302, "audio/g1.wav")]);

    let ac = AudioCenter::load_from_dirs(&[game.clone(), engine.clone()], SR);
    let _ = fs::remove_dir_all(&root);

    for slug in ["e1", "e2", "e3", "g1"] {
        assert!(ac.entry(slug).is_some(), "'{slug}' is in the merged catalog");
    }
    let e1 = ac.entry("e1").unwrap();
    assert_eq!((e1.bus, e1.default_gain), (AudioBus::Ui, 0.33), "the game's entry wins by id");
    assert!((secs(&ac, "e1") - 0.4).abs() < 0.01, "its file is found in the engine folder");
    // Catalog-wide settings come from the first folder with a catalog.
    assert_eq!(ac.bus_volume(AudioBus::Master), 0.5);

    assert_eq!(ac.clip_id("e3"), Some(302));
    assert_ne!(ac.clip_id("g1"), Some(302), "the game's new slug was moved to a free id");
    assert!((secs(&ac, "e3") - 0.6).abs() < 0.01, "e3 plays its own clip");
    assert!((secs(&ac, "g1") - 0.25).abs() < 0.01, "g1 plays its own clip");
    let errs = ac.load_errors().join("\n");
    assert!(errs.contains("'g1'") && errs.contains("'e3'"), "the move is reported: {errs}");

    let mut ids: Vec<u16> = ac.entries().iter().map(|e| e.clip_id).collect();
    ids.sort_unstable();
    let n = ids.len();
    ids.dedup();
    assert_eq!(ids.len(), n, "duplicate clip ids");
}

/// An earlier catalog that moves a slug to another id may give the freed id to another slug:
/// clashes are judged against the catalog as it is after the merge, whatever the line order.
#[test]
fn clip_id_clash_does_not_depend_on_line_order() {
    for b_first in [true, false] {
        let root = temp_dir(if b_first { "order_b" } else { "order_a" });
        let (game, engine) = (root.join("game"), root.join("engine"));
        write_tone(&engine, "audio/a.wav", 0.4);
        write_tone(&game, "audio/b.wav", 0.2);
        write_catalog(&engine, 0.8, vec![entry("a", 300, "audio/a.wav")]);
        // The game moves a to 302 and gives the freed 300 to its new slug b.
        let (a, b) = (entry("a", 302, "audio/a.wav"), entry("b", 300, "audio/b.wav"));
        write_catalog(&game, 0.8, if b_first { vec![b, a] } else { vec![a, b] });
        let ac = AudioCenter::load_from_dirs(&[game.clone(), engine.clone()], SR);
        let _ = fs::remove_dir_all(&root);

        assert_eq!((ac.clip_id("a"), ac.clip_id("b")), (Some(302), Some(300)), "b_first={b_first}");
        assert!(ac.load_errors().is_empty(), "b_first={b_first}: {:?}", ac.load_errors());
        assert!((secs(&ac, "a") - 0.4).abs() < 0.01, "b_first={b_first}: a plays its own clip");
        assert!((secs(&ac, "b") - 0.2).abs() < 0.01, "b_first={b_first}: b plays its own clip");
    }
}

/// A game catalog that swaps the ids of two engine slugs is not a clash.
#[test]
fn swapped_clip_ids_are_not_a_clash() {
    let root = temp_dir("swap");
    let (game, engine) = (root.join("game"), root.join("engine"));
    write_tone(&engine, "audio/a.wav", 0.4);
    write_tone(&engine, "audio/b.wav", 0.2);
    write_catalog(&engine, 0.8, vec![entry("a", 300, "audio/a.wav"), entry("b", 301, "audio/b.wav")]);
    write_catalog(&game, 0.8, vec![entry("a", 301, "audio/a.wav"), entry("b", 300, "audio/b.wav")]);
    let ac = AudioCenter::load_from_dirs(&[game.clone(), engine.clone()], SR);
    let _ = fs::remove_dir_all(&root);

    assert_eq!((ac.clip_id("a"), ac.clip_id("b")), (Some(301), Some(300)));
    assert!(ac.load_errors().is_empty(), "{:?}", ac.load_errors());
    assert!((secs(&ac, "a") - 0.4).abs() < 0.01, "a plays its own clip");
    assert!((secs(&ac, "b") - 0.2).abs() < 0.01, "b plays its own clip");
}

#[test]
fn missing_only_when_no_folder_has_it() {
    let root = temp_dir("missing");
    let (game, engine) = (root.join("game"), root.join("engine"));
    write_tone(&engine, "audio/m.wav", 0.4);
    write_catalog(&game, 0.8, vec![entry("m", 300, "audio/m.wav")]);
    write_catalog(&engine, 0.8, vec![entry("gone", 301, "audio/gone.wav")]);
    let ac = AudioCenter::load_from_dirs(&[game.clone(), engine.clone()], SR);
    let _ = fs::remove_dir_all(&root);

    assert!((secs(&ac, "m") - 0.4).abs() < 0.01, "m is found in the engine folder");
    let errs = ac.load_errors().join("\n");
    assert!(!errs.contains("'m'"), "m is not missing: {errs}");
    assert!(errs.contains("'gone'"), "a clip no folder has is reported: {errs}");
}

#[test]
fn earlier_folder_wins_even_at_another_path() {
    let root = temp_dir("path");
    let (game, engine) = (root.join("game"), root.join("engine"));
    write_tone(&engine, "audio/x.wav", 0.5);
    write_catalog(&engine, 0.8, vec![entry("x", 300, "audio/x.wav")]);
    write_tone(&game, "audio/sfx/x.wav", 0.2);
    let ac = AudioCenter::load_from_dirs(&[game.clone(), engine.clone()], SR);
    let _ = fs::remove_dir_all(&root);

    assert!((secs(&ac, "x") - 0.2).abs() < 0.01, "the game folder's file is heard");
    assert_eq!(ac.entry("x").unwrap().path, "audio/sfx/x.wav");
    assert_eq!(ac.clip_id("x"), Some(300), "the catalog entry keeps its id");
    assert!(ac.load_errors().is_empty(), "{:?}", ac.load_errors());
}

#[test]
fn two_files_of_one_stem_in_one_folder_are_still_an_error() {
    let root = temp_dir("dup");
    let (game, engine) = (root.join("game"), root.join("engine"));
    write_tone(&game, "audio/z.wav", 0.2);
    // Found after audio/z.wav (folders are walked in sorted order).
    write_tone(&game, "audio/zz/z.wav", 0.3);
    write_tone(&engine, "audio/z.wav", 0.5);
    let ac = AudioCenter::load_from_dirs(&[game.clone(), engine.clone()], SR);
    let _ = fs::remove_dir_all(&root);

    let errs = ac.load_errors();
    assert_eq!(errs.len(), 1, "{errs:?}");
    assert!(errs[0].contains("audio/zz/z.wav"), "{errs:?}");
    assert!((secs(&ac, "z") - 0.2).abs() < 0.01);
}

#[test]
fn single_folder_is_unchanged() {
    // A stock-like folder: the full default catalog, one catalogued file, one catalogued file
    // missing (replaced by a dropped file elsewhere), dropped files, a score-less setup.
    let root = temp_dir("single");
    let dir = root.join("assets");
    let mut cat = AudioCenterCatalog::default();
    cat.entries.push(entry("door_creak", 300, "audio/door_creak.wav"));
    cat.entries.push(entry("ghost_clip", 301, "audio/ghost_clip.wav"));
    fs::create_dir_all(dir.join("audio")).unwrap();
    fs::write(dir.join("audio/audio_center.toml"), toml::to_string(&cat).unwrap()).unwrap();
    write_tone(&dir, "audio/door_creak.wav", 0.4);
    write_tone(&dir, "audio/sfx/door_creak.wav", 0.1);
    write_tone(&dir, "audio/my_zap.wav", 0.3);
    write_tone(&dir, "music/stems/track_aether_ambient_synth.wav", 1.5);

    let one = AudioCenter::load_from_dir(&dir, SR);
    let listed = AudioCenter::load_from_dirs(std::slice::from_ref(&dir), SR);
    // Missing and empty folders after it change nothing either.
    fs::create_dir_all(root.join("empty")).unwrap();
    let padded = AudioCenter::load_from_dirs(&[dir.clone(), root.join("empty"), root.join("nope")], SR);
    let _ = fs::remove_dir_all(&root);

    assert_eq!(one.load_errors(), listed.load_errors());
    // With two folders a missing clip's message says no folder has it; nothing else differs.
    let padded_errors: Vec<String> =
        padded.load_errors().iter().map(|e| e.replace(" in any of the 2 assets folders", "")).collect();
    assert_eq!(one.load_errors(), &padded_errors[..]);
    for other in [&listed, &padded] {
        assert_eq!(one.entries(), other.entries());
        for bus in AudioBus::ALL {
            assert_eq!(one.bus_volume(bus), other.bus_volume(bus));
        }
        for e in one.entries() {
            assert_eq!(one.clip_duration_secs(&e.id), other.clip_duration_secs(&e.id), "{}", e.id);
        }
    }
    // What the single-folder rules give: the catalogued file beats the dropped one of the same
    // stem, a dropped file replaces a catalogued file that is gone, and the gone one is reported.
    assert!((secs(&one, "door_creak") - 0.4).abs() < 0.01);
    assert!((secs(&one, "track_aether_ambient_synth") - 1.5).abs() < 0.01);
    assert!(one.has_pcm("my_zap"));
    assert!(one.load_errors().join("\n").contains("ghost_clip"));
}

/// An earlier catalog that overrides a base slug without changing its clip_id and also gives the
/// same clip_id to another slug (in either line order) must detect the clash and move the new
/// slug to a free id so neither overwrites the other's audio.
#[test]
fn duplicate_clip_id_against_redeclared_or_sibling_entry_is_detected() {
    for new_first in [false, true] {
        let root = temp_dir(if new_first { "clash_redecl_first" } else { "clash_redecl_second" });
        let (game, engine) = (root.join("game"), root.join("engine"));
        write_tone(&engine, "audio/e1.wav", 0.4);
        write_tone(&game, "audio/g1.wav", 0.2);
        write_tone(&game, "audio/g2.wav", 0.3);
        write_tone(&game, "audio/g3.wav", 0.5);
        write_catalog(&engine, 0.8, vec![entry("e1", 300, "audio/e1.wav")]);

        let e1 = entry("e1", 300, "audio/e1.wav");
        let g1 = entry("g1", 300, "audio/g1.wav");
        // Also two brand-new entries within the same earlier catalog sharing clip_id 350.
        let g2 = entry("g2", 350, "audio/g2.wav");
        let g3 = entry("g3", 350, "audio/g3.wav");
        let list = if new_first { vec![g1, e1, g2, g3] } else { vec![e1, g1, g2, g3] };
        write_catalog(&game, 0.8, list);

        let ac = AudioCenter::load_from_dirs(&[game.clone(), engine.clone()], SR);
        let _ = fs::remove_dir_all(&root);

        assert_eq!(ac.clip_id("e1"), Some(300), "new_first={new_first}: existing slug keeps its clip_id");
        assert_ne!(ac.clip_id("g1"), Some(300), "new_first={new_first}: clashing new slug moves to a free id");
        assert_ne!(ac.clip_id("g2"), ac.clip_id("g3"), "new_first={new_first}: sibling clash moves to a free id");
        assert!((secs(&ac, "e1") - 0.4).abs() < 0.01, "new_first={new_first}: e1 keeps its audio");
        assert!((secs(&ac, "g1") - 0.2).abs() < 0.01, "new_first={new_first}: g1 keeps its audio");
        assert!((secs(&ac, "g2") - 0.3).abs() < 0.01, "new_first={new_first}: g2 keeps its audio");
        assert!((secs(&ac, "g3") - 0.5).abs() < 0.01, "new_first={new_first}: g3 keeps its audio");

        let errs = ac.load_errors().join("\n");
        assert!(errs.contains("'g1'") && errs.contains("'e1'"), "new_first={new_first}: {errs}");
        assert!(errs.contains("'g3'") && errs.contains("'g2'"), "new_first={new_first}: {errs}");
    }
}
