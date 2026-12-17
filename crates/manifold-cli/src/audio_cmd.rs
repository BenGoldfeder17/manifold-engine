//! `manifold audio validate | score | timeline | init-score`: authoring and verification of a
//! game's score and sound palette without speakers.

use manifold_audio::{
    AudioCenter, AudioCutOptions, AudioLoopOptions, AudioValidation, BindingCondition, PALETTE_TEMPLATE,
    SCORE_TEMPLATE, TimelineFile, cut_audio_by_loudness, decode_audio_file, encode_clip_wav, make_seamless_loop,
};
use manifold_core::world::RuleAction;
use manifold_gameplay::LevelManager;
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

/// The assets folders of `manifold audio ...`: every `--dir <folder>` in order (earlier
/// folders win), or `assets` when none is given.
pub fn audio_dirs(args: &[String]) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let mut i = 0;
    while i + 1 < args.len() {
        if args[i] == "--dir" {
            dirs.push(PathBuf::from(&args[i + 1]));
            i += 1;
        }
        i += 1;
    }
    if dirs.is_empty() { vec![PathBuf::from("assets")] } else { dirs }
}

/// The Audio Center over `dirs` (`AudioCenter::load_from_dirs`: catalogs merged, files and
/// exported sounds from every folder), or the built-in starter content when none exists. A
/// folder that does not exist is skipped, with a note on stderr when more than one was given.
pub fn load_center(dirs: &[PathBuf], sample_rate: u32) -> AudioCenter {
    if dirs.len() > 1 {
        for d in dirs.iter().filter(|d| !d.is_dir()) {
            eprintln!("manifold audio: --dir '{}' does not exist; skipped", d.display());
        }
    }
    if dirs.iter().any(|d| d.is_dir()) {
        AudioCenter::load_from_dirs(dirs, sample_rate)
    } else {
        AudioCenter::builtin_starter(sample_rate)
    }
}

/// `dirs` as `a, b` for messages.
fn dirs_label(dirs: &[PathBuf]) -> String {
    dirs.iter().map(|d| d.display().to_string()).collect::<Vec<_>>().join(", ")
}

/// Check every level's audio references (music / ambience tracks, audio rule actions) and the
/// score's `[levels.<id>]` ids against the Audio Center, and warn about proximity bindings
/// whose NPC, role, faction, actor or tag no level contains.
fn check_levels(ac: &AudioCenter, mgr: &LevelManager, v: &mut AudioValidation) {
    let ids: Vec<&str> = mgr.levels().iter().map(|l| l.id.as_str()).collect();
    for id in ac.score_file().levels.keys() {
        if !ids.contains(&id.as_str()) {
            v.errors.push(format!(
                "score.toml [levels.{id}]: no level '{id}' in the playlist (levels: {})",
                ids.join(", ")
            ));
        }
    }
    let states = ac.music_state_names();
    let stingers = ac.stinger_names();
    let params = ac.parameter_names().to_vec();
    let clip = |s: &str| ac.entry(s).is_some();
    // What the levels contain, for the score's proximity bindings.
    let (mut npc_ids, mut roles, mut factions) = (BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
    let (mut actor_ids, mut tags) = (BTreeSet::new(), BTreeSet::new());
    for d in mgr.levels() {
        let ctx = format!("level '{}'", d.id);
        for (what, t) in [("music_track", &d.music_track), ("ambience_track", &d.ambience_track)] {
            if let Some(t) = t
                && !clip(t)
            {
                v.errors.push(format!("{ctx}: {what} '{t}' is not a clip"));
            }
        }
        let world = match d.source.compile() {
            Ok((w, _)) => w,
            Err(e) => {
                v.warnings
                    .push(format!("{ctx}: not checked, it does not compile ({e}); run `manifold levels validate`"));
                continue;
            }
        };
        for n in &world.meta.npcs {
            npc_ids.insert(n.id.clone());
            roles.insert(n.role.as_str().to_string());
            factions.insert(n.faction.clone());
        }
        for a in &world.meta.actors {
            actor_ids.insert(a.id.clone());
            tags.extend(a.tag.clone());
        }
        let actions = world.meta.rules.iter().map(|r| (format!("rule '{}'", r.id), &r.actions)).chain(
            world.meta.npcs.iter().flat_map(|n| {
                n.dialogue.iter().flat_map(move |node| {
                    node.choices.iter().map(move |c| {
                        (format!("npc '{}' dialogue '{}' choice '{}'", n.id, node.id, c.label), &c.actions)
                    })
                })
            }),
        );
        for (where_, list) in actions {
            for a in list {
                let bad = match a {
                    RuleAction::SetMusicState { state } if !states.contains(state) => {
                        Some(format!("SetMusicState: unknown state '{state}' (states: {})", states.join(", ")))
                    }
                    RuleAction::PlayStinger { stinger } if !stingers.contains(stinger) => Some(format!(
                        "PlayStinger: unknown stinger '{stinger}' (stingers: {})",
                        if stingers.is_empty() { "none".to_string() } else { stingers.join(", ") }
                    )),
                    RuleAction::SetAudioParam { param, .. } if !params.contains(param) => {
                        Some(format!("SetAudioParam: unknown parameter '{param}' (parameters: {})", params.join(", ")))
                    }
                    RuleAction::PlaySfx { slug } if !clip(slug) && !ac.palette_has(slug) => {
                        Some(format!("PlaySfx: '{slug}' is neither a clip nor a palette sound"))
                    }
                    RuleAction::PlayMusic { track } if !clip(track) => {
                        Some(format!("PlayMusic: '{track}' is not a clip"))
                    }
                    RuleAction::SetAmbience { track } if !clip(track) => {
                        Some(format!("SetAmbience: '{track}' is not a clip"))
                    }
                    _ => None,
                };
                if let Some(b) = bad {
                    v.errors.push(format!("{ctx} {where_}: {b}"));
                }
            }
        }
    }
    // Proximity bindings whose target no level contains (a warning: the game may spawn it).
    for (i, c) in ac.binding_conditions().iter().enumerate() {
        let missing = match c {
            BindingCondition::NearNpc { id, .. } if !npc_ids.contains(id) => {
                Some(format!("near_npc '{id}': no level has an NPC with this id"))
            }
            BindingCondition::NearNpcRole { role, .. } if !roles.contains(role) => {
                Some(format!("near_npc_role '{role}': no level has an NPC with this role"))
            }
            BindingCondition::NearNpcFaction { faction, .. } if !factions.contains(faction) => {
                Some(format!("near_npc_faction '{faction}': no level has an NPC of this faction"))
            }
            BindingCondition::NearActor { id, .. } if !actor_ids.contains(id) => {
                Some(format!("near_actor '{id}': no level has an actor with this id"))
            }
            BindingCondition::NearActorTag { tag, .. } if !tags.contains(tag) => {
                Some(format!("near_actor_tag '{tag}': no level has an actor with this tag"))
            }
            _ => None,
        };
        if let Some(m) = missing {
            v.warnings
                .push(format!("score.toml binding {}: {m}; it holds only for one the game spawns at run time", i + 1));
        }
    }
}

/// Check the audio of `dirs` (see [`load_center`]) and the levels of the first of them that
/// exists (the built-in levels when none does).
pub fn validate(dirs: &[PathBuf]) -> Result<(), String> {
    let ac = load_center(dirs, 22_050);
    let mut v = ac.validate_content();
    let mgr = match dirs.iter().find(|d| d.is_dir()) {
        Some(dir) => LevelManager::load_from_dir(dir),
        None => Ok(LevelManager::builtin_starter()),
    };
    match mgr {
        Ok(m) => check_levels(&ac, &m, &mut v),
        Err(e) => v.errors.push(format!("level playlist: {e}")),
    }
    let palette = ac
        .palette_file()
        .map(|p| format!("{} events, {} sounds", p.events.len(), p.sounds.len()))
        .unwrap_or_else(|| "none".into());
    println!(
        "=== Manifold Audio validate ({}): score {} ({} states), palette {palette}, {} clips ===",
        dirs_label(dirs),
        ac.score_source(),
        ac.music_state_names().len(),
        ac.entries().len()
    );
    for e in &v.errors {
        println!("  [ERROR] {e}");
    }
    for w in &v.warnings {
        println!("  [WARN]  {w}");
    }
    println!("{} error(s), {} warning(s)", v.errors.len(), v.warnings.len());
    if v.errors.is_empty() { Ok(()) } else { Err(format!("audio validation failed with {} error(s)", v.errors.len())) }
}

pub fn print_score(dirs: &[PathBuf]) -> Result<(), String> {
    let ac = load_center(dirs, 22_050);
    for e in ac.load_errors() {
        println!("[LOAD ERROR] {e}");
    }
    print!("{}", ac.describe_score());
    match ac.palette_file() {
        Some(p) => {
            println!("Palette (seed {}, actor emitters {}):", p.seed, p.actor_emitters);
            for (section, map) in [("events", &p.events), ("sounds", &p.sounds)] {
                for (name, d) in map {
                    println!(
                        "  [{section}] {name}: {} ({:?}, gain {}, pitch {}+-{}, min_gap {} s, max_voices {})",
                        d.clips.join(" | "),
                        d.choose,
                        d.gain,
                        d.pitch,
                        d.pitch_variance,
                        d.min_gap,
                        d.max_voices
                    );
                }
            }
        }
        None => println!("Palette: none (the engine's default sounds)"),
    }
    Ok(())
}

pub fn timeline(dirs: &[PathBuf], file: &Path, out: &Path) -> Result<(), String> {
    let raw = fs::read_to_string(file).map_err(|e| format!("failed reading '{}': {e}", file.display()))?;
    let tl = TimelineFile::from_toml_str(&raw)?;
    let mut ac = load_center(dirs, tl.sample_rate);
    for e in ac.load_errors() {
        println!("[LOAD ERROR] {e}");
    }
    let r = ac.render_timeline(&tl)?;
    if let Some(parent) = out.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| format!("create dir error: {e}"))?;
    }
    fs::write(out, r.to_wav()).map_err(|e| format!("write error: {e}"))?;
    let s = &r.stats;
    println!("Rendered {} s at {} Hz -> {}", tl.seconds, tl.sample_rate, out.display());
    println!(
        "peak {:.4}  rms {:.4}  max_step {:.4} (frame {})  clicks(>0.25) {}",
        s.peak, s.rms, s.max_step, s.max_step_frame, s.clicks
    );
    println!("rms per second: {}", s.rms_per_second.iter().map(|x| format!("{x:.3}")).collect::<Vec<_>>().join(" "));
    for (secs, frame, state) in &r.transitions {
        println!("transition: {state} at {secs:.4} s (frame {frame})");
    }
    if let Some(st) = &r.final_state {
        println!(
            "final: state {}, layers {:?}, pending {:?}",
            st.music_state.as_deref().unwrap_or("none"),
            st.layer_gains,
            st.pending_transition
        );
    }
    Ok(())
}

pub fn init_score(dir: &Path, force: bool) -> Result<(), String> {
    let audio = dir.join("audio");
    fs::create_dir_all(&audio).map_err(|e| format!("failed creating '{}': {e}", audio.display()))?;
    let files = [("score.toml", SCORE_TEMPLATE), ("palette.toml", PALETTE_TEMPLATE)];
    // Check both before writing either: a refusal leaves the folder as it was.
    if !force {
        let existing: Vec<String> = files
            .iter()
            .map(|(n, _)| audio.join(n))
            .filter(|p| p.exists())
            .map(|p| format!("'{}'", p.display()))
            .collect();
        if !existing.is_empty() {
            return Err(format!(
                "{} already exist(s); nothing written (use --force to overwrite)",
                existing.join(" and ")
            ));
        }
    }
    for (name, text) in files {
        let path = audio.join(name);
        fs::write(&path, text).map_err(|e| format!("failed writing '{}': {e}", path.display()))?;
        println!("Wrote {}", path.display());
    }
    println!(
        "Next: edit them, then `manifold audio validate --dir {}` and `manifold audio score --dir {}`.",
        dir.display(),
        dir.display()
    );
    Ok(())
}

/// Split an audio recording (`.wav` or `.ogg`) into separate WAV clips by RMS loudness.
pub fn cut(input: &Path, out_dir: &Path, prefix: &str, opts: AudioCutOptions) -> Result<(), String> {
    let clip = decode_audio_file(input)?;
    let segs = cut_audio_by_loudness(&clip, &opts);
    if segs.is_empty() {
        return Err(format!(
            "no active audio segments found in '{}' above threshold {:.4} (min_clip {:.2}s)",
            input.display(),
            opts.threshold,
            opts.min_clip_secs
        ));
    }
    fs::create_dir_all(out_dir).map_err(|e| format!("create dir error: {e}"))?;
    let stem = if prefix.is_empty() { input.file_stem().and_then(|s| s.to_str()).unwrap_or("clip") } else { prefix };
    println!(
        "Cut '{}' ({} Hz) into {} clip(s) -> {}",
        input.display(),
        clip.sample_rate,
        segs.len(),
        out_dir.display()
    );
    for (idx, seg) in segs.iter().enumerate() {
        let out = out_dir.join(format!("{stem}_{:02}.wav", idx + 1));
        fs::write(&out, encode_clip_wav(&seg.clip)).map_err(|e| format!("failed writing '{}': {e}", out.display()))?;
        println!(
            "  [{:02}] {:.2}s..{:.2}s ({:.2}s, peak {:.3}) -> {}",
            idx + 1,
            seg.start_secs,
            seg.end_secs,
            seg.end_secs - seg.start_secs,
            seg.peak,
            out.display()
        );
    }
    Ok(())
}

/// Extract the steadiest stretch of a `.wav` or `.ogg` recording and crossfade it into a clean loop.
pub fn make_loop(input: &Path, out: &Path, opts: AudioLoopOptions) -> Result<(), String> {
    let clip = decode_audio_file(input)?;
    let looped = make_seamless_loop(&clip, &opts)?;
    if let Some(parent) = out.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| format!("create dir error: {e}"))?;
    }
    fs::write(out, encode_clip_wav(&looped)).map_err(|e| format!("failed writing '{}': {e}", out.display()))?;
    let dur = looped.samples_left.len() as f32 / looped.sample_rate.max(1) as f32;
    println!(
        "Wrote seamless loop ({:.2}s, {} Hz, fade={:.2}s, highpass={:.0} Hz, half_rate={}) -> {}",
        dur,
        looped.sample_rate,
        opts.fade_secs,
        opts.highpass_hz,
        opts.half_rate,
        out.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_warns_about_binding_targets_no_level_contains() {
        let mgr = LevelManager::builtin_starter();
        let world = mgr
            .levels()
            .iter()
            .filter_map(|d| d.source.compile().ok().map(|(w, _)| w))
            .find(|w| !w.meta.npcs.is_empty())
            .expect("a starter level with NPCs");
        let real = world.meta.npcs[0].id.clone();
        let mut ac = AudioCenter::builtin_starter(22_050);
        let bind = |cond: String| format!("[[bindings]]\n{cond}\nradius = 3.0\nstinger = \"s\"\n");
        let score = [
            "[stingers.s]\nclip = \"track_victory_horizon_theme\"\n".to_string(),
            bind(format!("near_npc = \"{real}\"")),
            bind("near_npc = \"ghost_npc\"".into()),
            bind("near_npc_faction = \"nobody_faction\"".into()),
            bind("near_actor = \"no_such_actor\"".into()),
            bind("near_actor_tag = \"no_such_tag\"".into()),
        ]
        .concat();
        ac.load_score_toml(&score, "test").unwrap();
        let mut v = AudioValidation::default();
        check_levels(&ac, &mgr, &mut v);
        let w = v.warnings.join("\n");
        for name in ["ghost_npc", "nobody_faction", "no_such_actor", "no_such_tag"] {
            assert!(w.contains(&format!("'{name}'")), "no warning for {name}: {w}");
        }
        assert!(!w.contains(&format!("'{real}'")), "an NPC a level has is not reported: {w}");
        assert!(v.errors.is_empty(), "{:?}", v.errors);
    }

    #[test]
    fn init_score_writes_nothing_when_either_file_exists() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../out/a1_review_init_score");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("audio")).unwrap();
        fs::write(dir.join("audio/palette.toml"), "# the game's own palette\n").unwrap();
        let e = init_score(&dir, false).unwrap_err();
        assert!(e.contains("palette.toml") && e.contains("--force"), "{e}");
        assert!(!dir.join("audio/score.toml").exists(), "score.toml was written before the refusal");
        assert_eq!(fs::read_to_string(dir.join("audio/palette.toml")).unwrap(), "# the game's own palette\n");
        init_score(&dir, true).unwrap();
        assert_eq!(fs::read_to_string(dir.join("audio/score.toml")).unwrap(), SCORE_TEMPLATE);
        assert_eq!(fs::read_to_string(dir.join("audio/palette.toml")).unwrap(), PALETTE_TEMPLATE);
        let _ = fs::remove_dir_all(&dir);
    }
}
