//! `validate` warns about things the player spawn cannot reach on foot and about hostile or
//! follower NPCs that cannot path to the spawn (issue 36). Errors stay errors.

use manifold_core::builder::{Patch, WorldBuilder};
use manifold_core::consts::{flag, mat};
use manifold_core::validate::validate;
use manifold_core::world::{
    ActorPhysicsDef, ActorSpawnDef, EdgeKind, LevelMeta, NpcBehavior, NpcDisposition, NpcRole,
    NpcSpawnDef, NpcTuning, Pose, TriggerSpawnDef, World,
};

fn room(b: &mut WorldBuilder, w: u32, h: u32) -> Patch {
    b.euclidean_room(w, h, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::CONCRETE, false, 0)
}

fn npc(id: &str, cell: u32, behavior: NpcBehavior, disposition: NpcDisposition) -> NpcSpawnDef {
    NpcSpawnDef {
        id: id.into(),
        name: id.into(),
        title: String::new(),
        faction: String::new(),
        role: NpcRole::Villager,
        disposition,
        behavior,
        pose: Pose::new(cell, 0.5, 0.5, 0.0),
        scale: 1.0,
        mesh_asset: "npc_guard".into(),
        health: 100.0,
        move_speed: 1.25,
        interact_radius: 1.85,
        sight_range: 6.0,
        waypoints: Vec::new(),
        greeting: String::new(),
        dialogue: Vec::new(),
        quest_id: None,
        quest_title: None,
        quest_objective: None,
        voice_sfx: None,
        portrait_color: [200, 200, 200],
        tuning: NpcTuning::default(),
    }
}

fn pickup(id: &str, cell: u32) -> ActorSpawnDef {
    ActorSpawnDef {
        id: id.into(),
        archetype: "prop".into(),
        pose: Pose::new(cell, 0.5, 0.5, 0.0),
        z_offset: 0.0,
        scale: 1.0,
        mesh_asset: None,
        audio_asset: None,
        tag: Some("pickup".into()),
        physics: ActorPhysicsDef::default(),
        pitch: 0.0,
        roll: 0.0,
        ..ActorSpawnDef::default()
    }
}

fn trigger(id: &str, cell: u32) -> TriggerSpawnDef {
    TriggerSpawnDef {
        id: id.into(),
        cell,
        pos: [0.5, 0.5],
        radius: 0.5,
        once: true,
        event_tag: String::new(),
    }
}

/// Room `a` (3x1, spawn in its west cell, exit on its north wall) and room `b` (2x1) with stuff in
/// it. `link` decides how (or whether) they are joined: Some(kind) = a doorway of that kind.
fn two_rooms(link: Option<EdgeKind>, void_between: bool) -> World {
    let mut b = WorldBuilder::new();
    let a = room(&mut b, 3, 1);
    let mid = if void_between { Some(room(&mut b, 1, 1)) } else { None };
    let c = room(&mut b, 2, 1);
    if let Some(m) = &mid {
        b.cell_mut(m.at(0, 0)).flags |= flag::VOID;
        b.link(a.at(2, 0), 0, m.at(0, 0), 2, EdgeKind::Open);
        b.link(m.at(0, 0), 0, c.at(0, 0), 2, EdgeKind::Open);
    } else if let Some(k) = link {
        b.link(a.at(2, 0), 0, c.at(0, 0), 2, k);
    }
    b.set_kind(a.at(0, 0), 1, EdgeKind::Exit);
    b.set_kind(c.at(1, 0), 1, EdgeKind::Exit);
    b.finish(LevelMeta {
        spawn: Pose::new(a.at(0, 0), 0.5, 0.5, 0.0),
        exits: vec![(a.at(0, 0), 1), (c.at(1, 0), 1)],
        npcs: vec![
            npc("brute", c.at(1, 0), NpcBehavior::ChaseHostile, NpcDisposition::Hostile),
            npc("friend", c.at(0, 0), NpcBehavior::Idle, NpcDisposition::Friendly),
        ],
        actors: vec![pickup("key", c.at(1, 0))],
        triggers: vec![trigger("plate", c.at(0, 0))],
        ..LevelMeta::default()
    })
}

#[test]
fn a_correct_level_has_no_reachability_warnings() {
    let r = validate(&two_rooms(Some(EdgeKind::Door), false));
    assert!(r.ok(), "{:?}", r.errors);
    assert!(r.reachability_warnings.is_empty(), "{:?}", r.reachability_warnings);
}

#[test]
fn unreachable_exit_npcs_pickup_and_trigger_are_warnings_not_errors() {
    let r = validate(&two_rooms(None, false));
    assert!(r.ok(), "the other exit is reachable, so no error: {:?}", r.errors);
    let w = r.reachability_warnings.join("\n");
    assert!(w.contains("exit (cell"), "{w}");
    assert!(w.contains("npc 'friend'"), "{w}");
    assert!(w.contains("actor 'key'"), "{w}");
    assert!(w.contains("trigger 'plate'"), "{w}");
    assert!(w.contains("npc 'brute' (hostile)") && w.contains("cannot walk to the player spawn"), "{w}");
    assert!(!w.contains("npc 'friend' (") , "an idle friendly NPC need not path to the player: {w}");
}

#[test]
fn a_void_room_counts_as_unreachable_ground() {
    let r = validate(&two_rooms(None, true));
    assert!(r.ok(), "{:?}", r.errors);
    let w = r.reachability_warnings.join("\n");
    assert!(w.contains("actor 'key'") && w.contains("trigger 'plate'"), "{w}");
    // The same geometry without the void flag is fine (the open cells are walkable).
    let mut open = two_rooms(None, true);
    for c in &mut open.cells {
        c.flags &= !flag::VOID;
    }
    let r = validate(&open);
    assert!(r.reachability_warnings.is_empty(), "{:?}", r.reachability_warnings);
}

#[test]
fn a_spawn_in_a_void_cell_is_an_error() {
    let mut w = two_rooms(Some(EdgeKind::Door), false);
    w.cell_mut(0).flags |= flag::VOID;
    let r = validate(&w);
    assert!(r.errors.iter().any(|e| e.contains("void cell")), "{:?}", r.errors);
}

#[test]
fn an_unreachable_showcase_is_a_warning() {
    let mut w = two_rooms(None, false);
    w.meta.showcases = vec![
        ("near".into(), Pose::new(0, 0.5, 0.5, 0.0)),
        ("far".into(), Pose::new(3, 0.5, 0.5, 0.0)),
    ];
    let r = validate(&w);
    let text = r.reachability_warnings.join("\n");
    assert!(text.contains("showcase 'far'"), "{text}");
    assert!(!text.contains("showcase 'near'"), "{text}");
}
