//! With `GameSession::death_ends_game` off, a stalker that caught the last player lets go of
//! it: it stops homing on the down player (also an `omniscient` one), goes back to patrolling,
//! reports the catch once, and hunts again after `revive_player`.

use manifold_assets::AssetRegistry;
use manifold_core::builder::{Patch, WorldBuilder};
use manifold_core::consts::mat;
use manifold_core::view::{GameStatus, PostProfile};
use manifold_core::world::{ActorSpawnDef, LevelMeta, Pose, StalkerTuning};
use manifold_gameplay::{AiBehaviorState, GameEvent, GameSession, PlayerInput};

const DT: f32 = 1.0 / 60.0;

/// A 9x9 open room: the player in its middle, a stalker with `tuning` three cells west of it.
fn session(tuning: StalkerTuning) -> (GameSession, usize, Patch) {
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(9, 9, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    let world = b.finish(LevelMeta { spawn: Pose::new(r.at(4, 4), 0.5, 0.5, 0.0), ..LevelMeta::default() });
    let mut s = GameSession::new(world, AssetRegistry::builtin_starter(), PostProfile::CleanModern);
    s.death_ends_game = false;
    let mut def = ActorSpawnDef::new("stalker", "stalker_ai", Pose::new(r.at(1, 4), 0.5, 0.5, 0.0));
    def.stalker = tuning;
    let i = s.spawn_actor_from_def(&def);
    (s, i, r)
}

fn xy(r: &Patch, p: Pose) -> [f32; 2] {
    let (cx, cy) = r.xy(p.cell);
    [cx as f32 + p.x, cy as f32 + p.y]
}

fn gap(s: &GameSession, i: usize, r: &Patch) -> f32 {
    let (a, p) = (xy(r, s.actors[i].pose), xy(r, s.player.pose));
    (a[0] - p[0]).hypot(a[1] - p[1])
}

/// Steps until the player is down (at most `secs`); returns the events of those steps.
fn until_caught(s: &mut GameSession, secs: f32) -> Vec<GameEvent> {
    let mut events = Vec::new();
    for _ in 0..(secs / DT) as usize {
        events.extend(s.step(&PlayerInput::default(), DT).events);
        if s.player.down {
            break;
        }
    }
    events
}

fn count(events: &[GameEvent], f: impl Fn(&GameEvent) -> bool) -> usize {
    events.iter().filter(|e| f(e)).count()
}

fn lets_go_of_a_down_player(tuning: StalkerTuning) {
    let omniscient = tuning.omniscient;
    let (mut s, i, r) = session(tuning);
    let events = until_caught(&mut s, 20.0);
    assert!(s.player.down, "the stalker caught the player (omniscient {omniscient})");
    assert_eq!(s.status, GameStatus::Playing);
    assert_eq!(count(&events, |e| matches!(e, GameEvent::PlayerDown { player: 0 })), 1);
    assert_eq!(count(&events, |e| matches!(e, GameEvent::PlayerCaught { by_actor_id } if by_actor_id == "stalker")), 1);

    // Twenty seconds with the player lying there: no second catch, the stalker patrols, and it
    // does not stand on the body (it wanders off instead of homing).
    let mut far = 0.0f32;
    let mut later = Vec::new();
    for _ in 0..(20.0 / DT) as usize {
        let out = s.step(&PlayerInput::default(), DT);
        assert_eq!(s.actors[i].ai_state, AiBehaviorState::Patrol, "omniscient {omniscient}");
        assert_eq!(out.threat_level, 0.0, "nothing threatens a down player");
        later.extend(out.events);
        far = far.max(gap(&s, i, &r));
    }
    assert_eq!(count(&later, |e| matches!(e, GameEvent::PlayerDown { .. } | GameEvent::PlayerCaught { .. })), 0);
    assert!(far > 1.5, "it left the player's side: furthest {far} cells (omniscient {omniscient})");

    // The respawn: the player stands again and is hunted and caught again.
    assert!(s.revive_player(0, 100.0));
    let events = until_caught(&mut s, 40.0);
    assert!(s.player.down, "hunted again after the revive (omniscient {omniscient})");
    assert_eq!(count(&events, |e| matches!(e, GameEvent::PlayerCaught { .. })), 1);
}

#[test]
fn a_stalker_lets_go_of_a_down_player() {
    lets_go_of_a_down_player(StalkerTuning::default());
}

#[test]
fn an_omniscient_stalker_lets_go_of_a_down_player() {
    lets_go_of_a_down_player(StalkerTuning { omniscient: true, ..StalkerTuning::default() });
}

#[test]
fn by_default_a_catch_is_still_game_over() {
    let (mut s, _, _) = session(StalkerTuning::default());
    s.death_ends_game = true;
    let events = until_caught_or_over(&mut s);
    assert_eq!(s.status, GameStatus::GameOver);
    assert!(!s.player.down);
    assert_eq!(count(&events, |e| matches!(e, GameEvent::PlayerCaught { .. })), 1);
    assert_eq!(count(&events, |e| matches!(e, GameEvent::PlayerDown { .. })), 0);
}

fn until_caught_or_over(s: &mut GameSession) -> Vec<GameEvent> {
    let mut events = Vec::new();
    for _ in 0..(20.0 / DT) as usize {
        events.extend(s.step(&PlayerInput::default(), DT).events);
        if s.status != GameStatus::Playing {
            break;
        }
    }
    events
}
