//! A game supplies its own interaction prompt per player with `GameSession::set_interact_prompt`
//! (for things that are not actors or NPCs), and `UiInteractPrompt` is re-exported.

use manifold_assets::AssetRegistry;
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::view::PostProfile;
use manifold_core::world::{ActorSpawnDef, LevelMeta, Pose, World};
use manifold_gameplay::{Actor, GameSession, PlayerInput, UiInteractPrompt};
use manifold_ui::{UiController, UiSettingsSnapshot};

const DT: f32 = 1.0 / 60.0;

fn world() -> (World, Pose) {
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(3, 3, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    let spawn = Pose::new(r.at(1, 1), 0.5, 0.5, 0.0);
    (b.finish(LevelMeta { spawn, ..LevelMeta::default() }), spawn)
}

fn session() -> GameSession {
    GameSession::new(world().0, AssetRegistry::builtin_starter(), PostProfile::CleanModern)
}

/// A body-less pickup right in front of the player, so the engine offers `Collect lantern`.
fn add_pickup(s: &mut GameSession) {
    let pose = Pose::new(s.player.pose.cell, 0.8, 0.5, 0.0);
    let mut def = ActorSpawnDef::new("lantern", "static_prop", pose);
    def.tag = Some("pickup".into());
    s.spawn_actor(Actor::from_spawn_def(&def));
}

fn run(s: &mut GameSession, steps: usize) {
    for _ in 0..steps {
        s.step(&PlayerInput::default(), DT);
    }
}

/// The prompt player `player`'s HUD is given.
fn hud_prompt(s: &GameSession, player: usize) -> Option<UiInteractPrompt> {
    s.build_ui_context_for_player(player, Vec::new(), UiSettingsSnapshot::default(), None).nearby_prompt
}

#[test]
fn the_builder_fills_the_defaults() {
    let p = UiInteractPrompt::new("E", "Chop Pine");
    assert_eq!(
        p,
        UiInteractPrompt {
            key_hint: "E".into(),
            label: "Chop Pine".into(),
            subtitle: String::new(),
            accent: UiInteractPrompt::DEFAULT_ACCENT
        }
    );
    let p = p.with_subtitle("TREE").with_accent([10, 200, 30]);
    assert_eq!(p.subtitle, "TREE");
    assert_eq!(p.accent, [10, 200, 30]);
}

#[test]
fn a_game_prompt_is_shown_and_survives_steps() {
    let mut s = session();
    run(&mut s, 2);
    assert_eq!(hud_prompt(&s, 0), None, "nothing in reach: no prompt");

    let chop = UiInteractPrompt::new("E", "Chop Pine");
    assert!(s.set_interact_prompt(0, Some(chop.clone())));
    assert_eq!(hud_prompt(&s, 0), Some(chop.clone()));
    assert_eq!(s.interact_prompt(0), Some(&chop));
    run(&mut s, 10);
    assert_eq!(hud_prompt(&s, 0), Some(chop.clone()), "the step does not wipe the game's prompt");
    assert_eq!(s.nearby_prompt, None, "the engine's own result is still its own");
    // `build_ui_context` is player 0's view.
    assert_eq!(s.build_ui_context(Vec::new(), UiSettingsSnapshot::default(), None).nearby_prompt, Some(chop));

    assert!(s.set_interact_prompt(0, None));
    assert_eq!(hud_prompt(&s, 0), None);
    assert_eq!(s.interact_prompt(0), None);
}

#[test]
fn the_game_prompt_wins_over_the_engine_prompt_and_clearing_brings_it_back() {
    let mut s = session();
    add_pickup(&mut s);
    run(&mut s, 1);
    let engine = s.nearby_prompt.clone().expect("the engine offers the pickup");
    assert_eq!(engine.label, "Collect lantern");
    assert_eq!(hud_prompt(&s, 0), Some(engine.clone()));

    let own = UiInteractPrompt::new("F", "Harvest Berries").with_subtitle("BUSH");
    s.set_interact_prompt(0, Some(own.clone()));
    run(&mut s, 3);
    assert_eq!(hud_prompt(&s, 0), Some(own));
    assert_eq!(s.nearby_prompt, Some(engine.clone()), "`nearby_prompt` keeps the engine's prompt");

    s.set_interact_prompt(0, None);
    run(&mut s, 1);
    assert_eq!(hud_prompt(&s, 0), Some(engine));
}

#[test]
fn prompts_are_per_player_and_follow_removed_guests() {
    let mut s = session();
    let (g1, g2) = (s.default_guest_spawn(1), s.default_guest_spawn(2));
    s.add_guest(g1).expect("guest 1");
    s.add_guest(g2).expect("guest 2");

    assert!(!s.set_interact_prompt(3, Some(UiInteractPrompt::new("E", "Nobody"))), "no player 3");
    assert!(s.interact_prompt_overrides.is_empty(), "a refused call changes nothing");
    assert_eq!(s.interact_prompt(3), None);

    let two = UiInteractPrompt::new("E", "Open Crate");
    assert!(s.set_interact_prompt(2, Some(two.clone())));
    run(&mut s, 2);
    assert_eq!(hud_prompt(&s, 0), None);
    assert_eq!(hud_prompt(&s, 1), None);
    assert_eq!(hud_prompt(&s, 2), Some(two.clone()));

    assert!(s.remove_guest(1).is_some());
    assert_eq!(hud_prompt(&s, 1), Some(two), "the former player 2 keeps its prompt as player 1");
    assert_eq!(hud_prompt(&s, 0), None);

    // Removing the player that owns a prompt drops the prompt.
    assert!(s.remove_guest(1).is_some());
    assert!(s.interact_prompt_overrides.iter().all(Option::is_none));
    assert_eq!(hud_prompt(&s, 0), None);
}

#[test]
fn replace_world_clears_game_prompts() {
    let mut s = session();
    s.set_interact_prompt(0, Some(UiInteractPrompt::new("E", "Chop Pine")));
    s.replace_world(world().0, PostProfile::CleanModern);
    assert!(s.interact_prompt_overrides.is_empty());
    assert_eq!(hud_prompt(&s, 0), None);
}

#[test]
fn a_restore_in_place_keeps_the_game_prompt() {
    let mut s = session();
    let state = s.capture_state();
    let chop = UiInteractPrompt::new("E", "Chop Pine");
    s.set_interact_prompt(0, Some(chop.clone()));
    s.restore_state(&state);
    assert_eq!(hud_prompt(&s, 0), Some(chop), "like `hud_custom`, the prompt belongs to the game");
}

/// Pixels that differ between two overlays of width `w`, below row `from_row` (the prompt pill
/// sits near the bottom; the crosshair at the centre, which is tinted while a prompt exists, is
/// above it).
fn differing(a: &[u8], b: &[u8], w: u32, from_row: u32) -> usize {
    let skip = (w * from_row) as usize;
    a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0).skip(skip).filter(|(x, y)| x != y).count()
}

#[test]
fn the_hud_draws_a_game_prompt_and_the_panel_switch_hides_it() {
    let mut s = session();
    run(&mut s, 1);
    let ui = UiController::new();
    let (w, h) = (640, 360);
    let render = |s: &GameSession| {
        let ctx = s.build_ui_context(Vec::new(), UiSettingsSnapshot::default(), None);
        ui.render_rgba(&ctx, w, h)
    };
    let bare = render(&s);
    s.set_interact_prompt(0, Some(UiInteractPrompt::new("E", "Chop Pine")));
    let with_prompt = render(&s);
    assert!(differing(&bare, &with_prompt, w, h * 6 / 10) > 200, "the prompt pill is drawn");

    s.hud.panels.interact_prompt = false;
    let hidden = render(&s);
    s.set_interact_prompt(0, None);
    let hidden_bare = render(&s);
    assert_eq!(
        differing(&hidden, &hidden_bare, w, h * 6 / 10),
        0,
        "`panels.interact_prompt = false` hides a game prompt"
    );
}
