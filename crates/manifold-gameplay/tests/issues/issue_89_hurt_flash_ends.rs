//! The hurt flash of the hit that ended the game fades out on the end screen instead of staying
//! at full strength (the session keeps being stepped while it is `GameOver`), and a paused
//! session keeps it.

use manifold_assets::AssetRegistry;
use manifold_core::builder::{Patch, WorldBuilder};
use manifold_core::consts::mat;
use manifold_core::view::{GameStatus, PostProfile};
use manifold_core::world::{LevelMeta, Pose};
use manifold_gameplay::{GameEvent, GameSession, HURT_FLASH_SECS, PlayerInput};
use manifold_ui::{UiRenderContext, UiSettingsSnapshot};

const DT: f32 = 1.0 / 60.0;

fn session() -> (GameSession, Patch) {
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(5, 5, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    let world = b.finish(LevelMeta { spawn: Pose::new(r.at(2, 2), 0.5, 0.5, 0.0), ..LevelMeta::default() });
    (GameSession::new(world, AssetRegistry::builtin_starter(), PostProfile::CleanModern), r)
}

fn ui(s: &GameSession, player: usize) -> UiRenderContext {
    s.build_ui_context_for_player(player, Vec::new(), UiSettingsSnapshot::default(), None)
}

#[test]
fn the_flash_fades_out_on_the_game_over_screen() {
    let (mut s, r) = session();
    let health = s.player.health;
    // A lethal hit from straight ahead.
    assert_eq!(s.damage_player_from(0, health + 10.0, "trap", r.at(3, 2), [0.5, 0.5]), health);
    assert_eq!(s.status, GameStatus::GameOver);
    let ctx = ui(&s, 0);
    assert_eq!(ctx.hurt_alpha, 1.0, "the killing hit flashes");
    assert!(ctx.hurt_angle.is_some_and(|a| a.abs() < 1e-3), "from ahead: {:?}", ctx.hurt_angle);

    // The end screen is stepped like any frame: the flash falls and is gone after its time.
    let mut last = 1.0;
    for frame in 0..(HURT_FLASH_SECS / DT).ceil() as usize + 1 {
        let out = s.step(&PlayerInput::default(), DT);
        if frame == 0 {
            assert!(out.events.iter().any(|e| matches!(e, GameEvent::PlayerCaught { .. })));
        }
        let alpha = ui(&s, 0).hurt_alpha;
        assert!(alpha <= last, "it only falls: {alpha} after {last}");
        last = alpha;
    }
    assert_eq!(s.status, GameStatus::GameOver);
    let ctx = ui(&s, 0);
    assert_eq!((ctx.hurt_alpha, ctx.hurt_angle), (0.0, None), "no indicator on the Game Over screen");
    assert_eq!(s.player.hurt_flash(), 0.0);
    assert_eq!(s.player.hurt_source(), None);
    for _ in 0..300 {
        s.step(&PlayerInput::default(), DT);
    }
    assert_eq!(ui(&s, 0).hurt_alpha, 0.0);
}

#[test]
fn the_flash_fades_for_every_player_once_all_are_down() {
    let (mut s, r) = session();
    s.add_guest(Pose::new(r.at(1, 1), 0.5, 0.5, 0.0)).expect("a second player");
    let (h0, h1) = (s.player(0).health, s.player(1).health);
    assert_eq!(s.damage_player(0, h0, "gas"), h0);
    assert_eq!(s.status, GameStatus::Playing, "a guest still stands");
    assert_eq!(s.damage_player(1, h1, "gas"), h1);
    assert_eq!(s.status, GameStatus::GameOver);
    assert_eq!((ui(&s, 0).hurt_alpha, ui(&s, 1).hurt_alpha), (1.0, 1.0));
    for _ in 0..(HURT_FLASH_SECS / DT).ceil() as usize + 1 {
        s.step_players(&[PlayerInput::default(), PlayerInput::default()], DT);
    }
    assert_eq!((ui(&s, 0).hurt_alpha, ui(&s, 1).hurt_alpha), (0.0, 0.0));
}

#[test]
fn a_pause_keeps_the_flash() {
    let (mut s, _) = session();
    assert_eq!(s.damage_player(0, 10.0, "thorns"), 10.0);
    s.step(&PlayerInput::default(), DT);
    let before = s.player.hurt_flash();
    assert!(before > 0.0 && before < 1.0);
    s.status = GameStatus::Paused;
    for _ in 0..120 {
        s.step(&PlayerInput::default(), DT);
    }
    assert_eq!(s.player.hurt_flash(), before, "time stands still while paused");
    s.status = GameStatus::Playing;
    for _ in 0..(HURT_FLASH_SECS / DT).ceil() as usize + 1 {
        s.step(&PlayerInput::default(), DT);
    }
    assert_eq!(s.player.hurt_flash(), 0.0);
}
