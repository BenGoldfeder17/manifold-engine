//! `manifold audio validate | score | timeline | init-score`: authoring and verification of a
//! game's score and sound palette without speakers.

use manifold_audio::{AudioCenter, AudioValidation, PALETTE_TEMPLATE, SCORE_TEMPLATE, TimelineFile};
use manifold_core::world::RuleAction;
use manifold_gameplay::LevelManager;
use std::fs;
use std::path::Path;

fn load_center(dir: &Path, sample_rate: u32) -> AudioCenter {
    if dir.is_dir() {
        AudioCenter::load_from_dir(dir, sample_rate)
    } else {
        AudioCenter::builtin_starter(sample_rate)
    }
}

/// Check every level's audio references (music / ambience tracks, audio rule actions) and the
/// score's `[levels.<id>]` ids against the Audio Center.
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
                v.warnings.push(format!("{ctx}: not checked, it does not compile ({e}); run `manifold levels validate`"));
                continue;
            }
        };
        let actions = world.meta.rules.iter().map(|r| (format!("rule '{}'", r.id), &r.actions)).chain(
            world.meta.npcs.iter().flat_map(|n| {
                n.dialogue.iter().flat_map(move |node| {
                    node.choices
                        .iter()
                        .map(move |c| (format!("npc '{}' dialogue '{}' choice '{}'", n.id, node.id, c.label), &c.actions))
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
                    RuleAction::PlayMusic { track } if !clip(track) => Some(format!("PlayMusic: '{track}' is not a clip")),
                    RuleAction::SetAmbience { track } if !clip(track) => Some(format!("SetAmbience: '{track}' is not a clip")),
                    _ => None,
                };
                if let Some(b) = bad {
                    v.errors.push(format!("{ctx} {where_}: {b}"));
                }
            }
        }
    }
}

pub fn validate(dir: &Path) -> Result<(), String> {
    let ac = load_center(dir, 22_050);
    let mut v = ac.validate_content();
    let mgr = if dir.is_dir() {
        LevelManager::load_from_dir(dir)
    } else {
        Ok(LevelManager::builtin_starter())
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
        dir.display(),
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
    if v.errors.is_empty() {
        Ok(())
    } else {
        Err(format!("audio validation failed with {} error(s)", v.errors.len()))
    }
}

pub fn print_score(dir: &Path) -> Result<(), String> {
    let ac = load_center(dir, 22_050);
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

pub fn timeline(dir: &Path, file: &Path, out: &Path) -> Result<(), String> {
    let raw = fs::read_to_string(file).map_err(|e| format!("failed reading '{}': {e}", file.display()))?;
    let tl = TimelineFile::from_toml_str(&raw)?;
    let mut ac = load_center(dir, tl.sample_rate);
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
    println!("peak {:.4}  rms {:.4}  max_step {:.4} (frame {})  clicks(>0.25) {}", s.peak, s.rms, s.max_step, s.max_step_frame, s.clicks);
    println!(
        "rms per second: {}",
        s.rms_per_second.iter().map(|x| format!("{x:.3}")).collect::<Vec<_>>().join(" ")
    );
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
    for (name, text) in [("score.toml", SCORE_TEMPLATE), ("palette.toml", PALETTE_TEMPLATE)] {
        let path = audio.join(name);
        if path.exists() && !force {
            return Err(format!("'{}' already exists (use --force to overwrite)", path.display()));
        }
        fs::write(&path, text).map_err(|e| format!("failed writing '{}': {e}", path.display()))?;
        println!("Wrote {}", path.display());
    }
    println!("Next: edit them, then `manifold audio validate --dir {}` and `manifold audio score --dir {}`.", dir.display(), dir.display());
    Ok(())
}
