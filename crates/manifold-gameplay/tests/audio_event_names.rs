//! Every `GameEvent` has a sound name a palette or score binding can use, and every name in
//! `manifold_audio::GAME_EVENT_SOUND_NAMES` belongs to an event, so the weapon, NPC-damage and
//! void events can be re-skinned like the older ones.

use manifold_audio::GAME_EVENT_SOUND_NAMES;
use manifold_gameplay::GameEvent;
use manifold_gameplay::session_audio::game_event_sound_name;

fn s(v: &str) -> String {
    v.to_string()
}

/// One value of every `GameEvent` variant (add new variants here).
fn every_event() -> Vec<GameEvent> {
    vec![
        GameEvent::ActorInteracted { actor_id: s("a"), tag: None },
        GameEvent::ActorDestroyed { actor_id: s("a") },
        GameEvent::TriggerEntered { trigger_id: s("t"), event_tag: s("e") },
        GameEvent::DoorOpened { door_id: s("d") },
        GameEvent::PlayerJumped,
        GameEvent::PlayerFired,
        GameEvent::Explosion { cell: 0, pos: [0.5; 3], radius: 1.0, owner_id: s("player") },
        GameEvent::ExitReached { cell: 0, edge: 0 },
        GameEvent::PlayerCaught { by_actor_id: s("void") },
        GameEvent::LightsChanged { count: 1 },
        GameEvent::PortalMirrored { mirrored: true },
        GameEvent::NpcTalked { npc_id: s("n") },
        GameEvent::NpcDialogueChoice { npc_id: s("n"), choice_label: s("c") },
        GameEvent::QuestStarted { quest_id: s("q") },
        GameEvent::QuestCompleted { quest_id: s("q") },
        GameEvent::NpcDefeated { npc_id: s("n") },
        GameEvent::NpcDamaged { npc_id: s("n"), amount: 10.0, cell: 0, pos: [0.5; 3], source: s("player") },
        GameEvent::WeaponFired { weapon_id: s("smg"), pellets: 1, cell: 0, pos: [0.5; 3], dir: [1.0, 0.0, 0.0] },
        GameEvent::WeaponDryFired { weapon_id: s("smg") },
        GameEvent::WeaponReloadStarted { weapon_id: s("smg") },
        GameEvent::WeaponReloadFinished { weapon_id: s("smg") },
        GameEvent::WeaponEquipped { weapon_id: s("smg") },
        GameEvent::JumpPadLaunched { field_id: s("f") },
        GameEvent::PlayerWaterEntered,
        GameEvent::ConstraintBroken { name: s("rope") },
        GameEvent::NpcFell { npc_id: s("n") },
        GameEvent::PlayerDown { player: 1 },
        GameEvent::PlayerDamaged { player: 0, amount: 10.0, health: 90.0, source: s("npc:n"), from: None },
        GameEvent::NpcBlocked { npc_id: s("n"), body_id: 1, actor_id: None, cell: 0, pos: [0.5; 2] },
    ]
}

#[test]
fn every_game_event_has_a_listed_sound_name_and_every_name_an_event() {
    let mut seen = Vec::new();
    for ev in every_event() {
        let (name, _) = game_event_sound_name(&ev).unwrap_or_else(|| panic!("{ev:?} has no sound name"));
        assert!(GAME_EVENT_SOUND_NAMES.contains(&name), "{name} is missing from GAME_EVENT_SOUND_NAMES");
        assert!(!seen.contains(&name), "two events share the name {name}");
        seen.push(name);
    }
    for name in GAME_EVENT_SOUND_NAMES {
        assert!(seen.contains(name), "no event is called {name}");
    }
}

#[test]
fn new_events_carry_their_subject_id() {
    let id = |ev: GameEvent| game_event_sound_name(&ev).and_then(|(_, id)| id);
    assert_eq!(
        id(GameEvent::WeaponFired {
            weapon_id: s("shotgun"),
            pellets: 8,
            cell: 0,
            pos: [0.5; 3],
            dir: [1.0, 0.0, 0.0]
        }),
        Some(s("shotgun"))
    );
    assert_eq!(
        id(GameEvent::NpcDamaged { npc_id: s("guard"), amount: 5.0, cell: 0, pos: [0.5; 3], source: s("player") }),
        Some(s("guard"))
    );
    assert_eq!(id(GameEvent::NpcFell { npc_id: s("drone") }), Some(s("drone")));
}
