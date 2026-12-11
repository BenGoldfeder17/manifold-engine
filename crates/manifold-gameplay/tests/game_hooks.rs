//! Regression and feature tests for `GameSession`, NPCs and the `LevelManager`.

use manifold_assets::AssetRegistry;
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::view::{GameStatus, PostProfile, SoundAt};
use manifold_core::world::{
    ActorPhysicsDef, ActorSpawnDef, CellId, ConstraintDef, ConstraintKind, DialogueChoiceDef,
    DialogueNodeDef, DoorSpawnDef, EdgeKind, EventRuleDef, LevelMeta, NpcBehavior, NpcDisposition,
    NpcRole, NpcSpawnDef, NpcTuning, Pose, RuleAction, RuleCondition, World,
};
use manifold_gameplay::{
    GameEvent, GameSession, LevelDescriptor, LevelManager, LevelSource, PlayerInput, QuestEntry,
    QuestStatus,
};
use manifold_physics::{DEFAULT_EXPLOSION_DAMAGE, Projectile};

const DT: f32 = 1.0 / 60.0;

fn session(world: World) -> GameSession {
    GameSession::new(
        world,
        AssetRegistry::builtin_starter(),
        PostProfile::CleanModern,
    )
}

fn idle() -> PlayerInput {
    PlayerInput::default()
}

fn interact() -> PlayerInput {
    PlayerInput {
        interact: true,
        ..PlayerInput::default()
    }
}

/// Open-sky rectangular room; returns the builder and the patch.
fn room(b: &mut WorldBuilder, w: u32, h: u32, floor_z: f32) -> manifold_core::builder::Patch {
    b.euclidean_room(
        w,
        h,
        floor_z,
        floor_z + 2.5,
        mat::CONCRETE,
        mat::BRICK,
        mat::SKY,
        true,
        0,
    )
}

fn npc_def(
    id: &str,
    pose: Pose,
    behavior: NpcBehavior,
    disposition: NpcDisposition,
) -> NpcSpawnDef {
    NpcSpawnDef {
        id: id.into(),
        name: format!("Npc {id}"),
        title: String::new(),
        faction: String::new(),
        role: NpcRole::Villager,
        disposition,
        behavior,
        pose,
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

fn actor_def(id: &str, pose: Pose, mesh: Option<&str>, tag: Option<&str>) -> ActorSpawnDef {
    ActorSpawnDef {
        id: id.into(),
        archetype: "prop".into(),
        pose,
        z_offset: 0.0,
        scale: 1.0,
        mesh_asset: mesh.map(str::to_string),
        audio_asset: None,
        tag: tag.map(str::to_string),
        physics: ActorPhysicsDef::default(),
        pitch: 0.0,
        roll: 0.0,
        ..ActorSpawnDef::default()
    }
}

fn bolt(
    owner: &str,
    cell: CellId,
    x: f32,
    y: f32,
    z: f32,
    vel: [f32; 3],
    damage: f32,
) -> Projectile {
    Projectile {
        id: 0,
        owner_id: owner.into(),
        pose: Pose::new(cell, x, y, 0.0),
        z,
        vel,
        radius: 0.05,
        gravity_scale: 0.0,
        damage,
        bounces_left: 0,
        restitution: 0.2,
        explosion_radius: 0.0,
        explosion_force: 0.0,
        explosion_damage: DEFAULT_EXPLOSION_DAMAGE,
        explosion_splash_damage: manifold_physics::DEFAULT_SPLASH_DAMAGE,
        lifetime: 3.0,
        color: [1.0, 0.2, 0.1],
        tag: "test_bolt".into(),
    }
}

fn rule(id: &str, once: bool, when: RuleCondition, actions: Vec<RuleAction>) -> EventRuleDef {
    EventRuleDef {
        id: id.into(),
        once,
        when,
        require_item: None,
        actions,
    }
}

fn count_sfx(s: &GameSession, slug: &str) -> usize {
    s.queued_sfx.iter().filter(|x| *x == slug).count()
}

fn run(s: &mut GameSession, input: &PlayerInput, secs: f32) -> Vec<GameEvent> {
    let mut all = Vec::new();
    let n = (secs / DT).round() as usize;
    for _ in 0..n {
        all.extend(s.step(input, DT).events);
    }
    all
}

// ---------------------------------------------------------------------------------------------
// Issue 3: death from any cause ends the game
// ---------------------------------------------------------------------------------------------

#[test]
fn an_explosion_that_takes_the_players_last_hp_ends_the_game() {
    let mut b = WorldBuilder::new();
    let r = room(&mut b, 2, 2, 0.0);
    let world = b.finish(LevelMeta {
        spawn: Pose::new(r.at(0, 0), 0.5, 0.5, 0.0),
        ..LevelMeta::default()
    });
    let mut s = session(world);
    s.player.health = 10.0;
    let (mut ev, mut dirty, mut snd) = (Vec::new(), Vec::new(), Vec::<SoundAt>::new());
    let p = s.player.pose;
    s.trigger_explosion(
        p.cell,
        [p.x, p.y, 0.45],
        2.5,
        4.0,
        35.0,
        &mut ev,
        &mut dirty,
        &mut snd,
    );
    assert!(s.player.health <= 0.0);
    let out = s.step(&idle(), DT);
    assert_eq!(s.status, GameStatus::GameOver);
    assert!(out.events.contains(&GameEvent::PlayerCaught {
        by_actor_id: "environment".into()
    }));
}

// ---------------------------------------------------------------------------------------------
// Issue 4: ChaseHostile pathing
// ---------------------------------------------------------------------------------------------

#[test]
fn a_hostile_npc_walks_around_a_wall_to_the_doorway_instead_of_into_the_wall() {
    // 2x2 room with a wall between (0,0) and (1,0): the player is just behind the wall.
    let mut b = WorldBuilder::new();
    let r = room(&mut b, 2, 2, 0.0);
    b.set_kind(r.at(0, 0), 0, EdgeKind::Wall);
    let npc = npc_def(
        "brute",
        Pose::new(r.at(0, 0), 0.5, 0.5, 0.0),
        NpcBehavior::ChaseHostile,
        NpcDisposition::Hostile,
    );
    let world = b.finish(LevelMeta {
        spawn: Pose::new(r.at(1, 0), 0.5, 0.5, 0.0),
        npcs: vec![npc],
        ..LevelMeta::default()
    });
    let mut s = session(world);
    s.player.health = 10_000.0;
    let mut reached = false;
    for _ in 0..(6.0 / DT) as usize {
        s.step(&idle(), DT);
        if s.npcs[0].pose.cell == r.at(1, 0) {
            reached = true;
            break;
        }
    }
    assert!(
        reached,
        "the hostile must take the walkable path round the wall, ended at cell {} ({:.2},{:.2})",
        s.npcs[0].pose.cell, s.npcs[0].pose.x, s.npcs[0].pose.y
    );
}

#[test]
fn a_hostile_npc_whose_beeline_snags_a_door_jamb_steps_through_the_doorway() {
    // Two cells joined by a doorway (opening y in 0.26..0.74). NPC and player both stand at
    // y = 0.30: the line of sight passes through the opening, but the NPC's body hits the jamb.
    let mut b = WorldBuilder::new();
    let r = room(&mut b, 2, 1, 0.0);
    b.set_kind(r.at(0, 0), 0, EdgeKind::Door);
    let npc = npc_def(
        "brute",
        Pose::new(r.at(0, 0), 0.5, 0.30, 0.0),
        NpcBehavior::ChaseHostile,
        NpcDisposition::Hostile,
    );
    let world = b.finish(LevelMeta {
        spawn: Pose::new(r.at(1, 0), 0.8, 0.30, 0.0),
        npcs: vec![npc],
        ..LevelMeta::default()
    });
    let mut s = session(world);
    s.player.health = 10_000.0;
    let mut reached = false;
    for _ in 0..(4.0 / DT) as usize {
        s.step(&idle(), DT);
        if s.npcs[0].pose.cell == r.at(1, 0) {
            reached = true;
            break;
        }
    }
    assert!(
        reached,
        "the hostile must step through the doorway, stuck at ({:.2},{:.2})",
        s.npcs[0].pose.x, s.npcs[0].pose.y
    );
}

#[test]
fn an_out_of_sight_hostile_npc_hunts_only_when_its_chase_range_covers_the_path() {
    // 3x2 room; walls between (0,0)-(1,0) and (1,0)-(2,0): from (0,0) to the player at (2,0)
    // the walkable path is (0,0)->(0,1)->(1,1)->(2,1)->(2,0), four cells, with no line of sight.
    let build = |chase_cells: u32| {
        let mut b = WorldBuilder::new();
        let r = room(&mut b, 3, 2, 0.0);
        b.set_kind(r.at(0, 0), 0, EdgeKind::Wall);
        b.set_kind(r.at(1, 0), 0, EdgeKind::Wall);
        let mut npc = npc_def(
            "hunter",
            Pose::new(r.at(0, 0), 0.5, 0.5, 0.0),
            NpcBehavior::ChaseHostile,
            NpcDisposition::Hostile,
        );
        npc.tuning.chase_cells = chase_cells;
        let world = b.finish(LevelMeta {
            spawn: Pose::new(r.at(2, 0), 0.5, 0.5, 0.0),
            npcs: vec![npc],
            ..LevelMeta::default()
        });
        (session(world), r)
    };
    let (mut short, r) = build(3);
    run(&mut short, &idle(), 1.0);
    let n = &short.npcs[0];
    assert_eq!(n.pose.cell, r.at(0, 0));
    assert!(
        (n.pose.x - 0.5).abs() < 1e-4 && (n.pose.y - 0.5).abs() < 1e-4,
        "out of range: stays put"
    );

    let (mut long, r) = build(4);
    run(&mut long, &idle(), 1.0);
    let n = &long.npcs[0];
    assert!(
        n.pose.cell != r.at(0, 0) || n.pose.y > 0.7,
        "in range: hunts north along the path, at cell {} ({:.2},{:.2})",
        n.pose.cell,
        n.pose.x,
        n.pose.y
    );
}

// ---------------------------------------------------------------------------------------------
// Issue 5: shooter names and NPC hitbox height
// ---------------------------------------------------------------------------------------------

#[test]
fn a_ranged_hit_names_the_npc_that_fired_it() {
    let mut b = WorldBuilder::new();
    let r = room(&mut b, 3, 1, 0.0);
    let mut sniper = npc_def(
        "sniper",
        Pose::new(r.at(2, 0), 0.5, 0.5, 0.0),
        NpcBehavior::Idle,
        NpcDisposition::Hostile,
    );
    sniper.name = "Sniper Voss".into();
    let world = b.finish(LevelMeta {
        spawn: Pose::new(r.at(0, 0), 0.5, 0.5, 0.0),
        npcs: vec![sniper],
        ..LevelMeta::default()
    });
    let mut s = session(world);
    s.player.health = 5.0;
    s.physics.spawn_projectile(bolt(
        "npc:sniper",
        r.at(0, 0),
        0.9,
        0.5,
        0.5,
        [-6.0, 0.0, 0.0],
        20.0,
    ));
    let ev = run(&mut s, &idle(), 0.3);
    assert!(ev.contains(&GameEvent::PlayerCaught {
        by_actor_id: "npc:sniper".into()
    }));
    let msg = s.hud.message.clone().unwrap_or_default();
    assert!(
        msg.contains("SNIPER VOSS"),
        "HUD message must name the shooter, got {msg:?}"
    );
}

#[test]
fn a_hovering_npc_is_hit_where_it_is_drawn_not_on_the_floor_below() {
    let mut b = WorldBuilder::new();
    let r = room(&mut b, 3, 1, 0.0);
    let mut drone = npc_def(
        "drone",
        Pose::new(r.at(1, 0), 0.5, 0.5, 0.0),
        NpcBehavior::Idle,
        NpcDisposition::Hostile,
    );
    drone.tuning.hover = 1.0;
    let world = b.finish(LevelMeta {
        spawn: Pose::new(r.at(0, 0), 0.2, 0.2, 0.0),
        npcs: vec![drone],
        ..LevelMeta::default()
    });
    let mut s = session(world);
    s.step(&idle(), DT);
    // A bolt at knee height passes under the hovering drone...
    s.physics.spawn_projectile(bolt(
        "player",
        r.at(1, 0),
        0.05,
        0.5,
        0.3,
        [6.0, 0.0, 0.0],
        25.0,
    ));
    run(&mut s, &idle(), 0.5);
    assert_eq!(
        s.npcs[0].health, 100.0,
        "a bolt under the drone must miss it"
    );
    // ...and one at its drawn height hits it.
    s.physics.spawn_projectile(bolt(
        "player",
        r.at(1, 0),
        0.05,
        0.5,
        1.45,
        [6.0, 0.0, 0.0],
        25.0,
    ));
    run(&mut s, &idle(), 0.5);
    assert_eq!(
        s.npcs[0].health, 75.0,
        "a bolt at the drone's height must hit it"
    );
}

// ---------------------------------------------------------------------------------------------
// Review findings
// ---------------------------------------------------------------------------------------------

#[test]
fn the_player_cannot_walk_through_an_npc() {
    let mut b = WorldBuilder::new();
    let r = room(&mut b, 3, 1, 0.0);
    let npc = npc_def(
        "statue",
        Pose::new(r.at(1, 0), 0.3, 0.5, 0.0),
        NpcBehavior::Idle,
        NpcDisposition::Neutral,
    );
    let world = b.finish(LevelMeta {
        spawn: Pose::new(r.at(0, 0), 0.5, 0.5, 0.0),
        npcs: vec![npc],
        ..LevelMeta::default()
    });
    let mut s = session(world);
    let walk = PlayerInput {
        move_forward: 1.0,
        ..PlayerInput::default()
    };
    let npc_x = 1.3f32;
    for _ in 0..(1.5 / DT) as usize {
        s.step(&walk, DT);
        let gx = (s.player.pose.cell - r.at(0, 0)) as f32 + s.player.pose.x;
        assert!(
            gx <= npc_x - 0.37,
            "player at x={gx:.3} walked into the NPC at x={npc_x}"
        );
    }
}

fn two_level_manager() -> LevelManager {
    let a = manifold_assets::starter_scifi_reactor_blueprint();
    let b = manifold_assets::starter_euclidean_blueprint();
    let desc = |id: &str, next: Option<&str>, bp| LevelDescriptor {
        id: id.into(),
        title: id.into(),
        description: String::new(),
        geometry_mode: manifold_core::world::GeometryMode::Euclidean,
        music_track: None,
        ambience_track: None,
        next_level: next.map(str::to_string),
        source: LevelSource::InlineBlueprint(Box::new(bp)),
    };
    LevelManager::from_descriptors(
        "test",
        AssetRegistry::builtin_starter(),
        vec![desc("a", Some("b"), a), desc("b", None, b)],
        Some("a"),
        true,
    )
    .expect("levels compile")
}

fn collect_card(mgr: &mut LevelManager) {
    let card = mgr
        .session()
        .actors
        .iter()
        .find(|a| a.id == "clearance_card")
        .unwrap()
        .pose;
    mgr.session_mut().player.pose = card;
    let out = mgr.session_mut().step(&interact(), 0.02);
    mgr.process_events(&out.events, 0.02);
    assert!(mgr.session().collected_items.contains("clearance_card"));
}

fn door_open(s: &GameSession, id: &str) -> bool {
    let d = s.doors.iter().find(|d| d.def.id == id).unwrap();
    d.def.open && s.world.cell(d.def.cell).edges[d.def.edge as usize].kind == d.def.open_kind
}

#[test]
fn a_checkpoint_restores_the_level_state_not_just_the_player_pose() {
    let mut mgr = two_level_manager();
    collect_card(&mut mgr);
    assert!(door_open(mgr.session(), "medbay_bulkhead"));
    mgr.save_checkpoint();
    mgr.session_mut().player.health = 7.0;
    mgr.session_mut().player.ammo = 0;

    assert!(mgr.restore_checkpoint().unwrap());
    let s = mgr.session();
    assert!(
        door_open(s, "medbay_bulkhead"),
        "the opened door must stay open"
    );
    assert!(
        s.collected_items.contains("clearance_card"),
        "the keycard must still be held"
    );
    assert!(
        !s.actors.iter().any(|a| a.id == "clearance_card" && a.alive),
        "the collected card must not respawn"
    );
    assert_eq!(s.player.health, 100.0);
    assert_eq!(s.player.ammo, 24);
}

#[test]
fn items_and_completed_quests_carry_into_the_next_level() {
    let mut mgr = two_level_manager();
    collect_card(&mut mgr);
    mgr.session_mut().quests.push(QuestEntry {
        id: "first_steps".into(),
        title: "First Steps".into(),
        objective: "done".into(),
        status: QuestStatus::Completed,
        reward_item: None,
    });
    assert!(mgr.load_next_level().unwrap());
    assert_eq!(mgr.current_level().id, "b");
    let s = mgr.session();
    assert!(s.collected_items.contains("clearance_card"));
    assert!(
        s.quests
            .iter()
            .any(|q| q.id == "first_steps" && q.status == QuestStatus::Completed)
    );
    assert!(mgr.progress.collected_items.contains("clearance_card"));
}

#[test]
fn auto_respawn_shows_game_over_first_and_stays_in_the_current_level() {
    let mut mgr = two_level_manager();
    mgr.save_checkpoint(); // a manual checkpoint in level "a"
    assert!(mgr.load_next_level().unwrap());
    assert_eq!(mgr.current_level().id, "b");
    let respawns_before = mgr.progress.respawns;

    let die = |mgr: &mut LevelManager| {
        mgr.session_mut().player.health = 0.0;
        let out = mgr.session_mut().step(&idle(), DT);
        mgr.process_events(&out.events, DT);
    };
    die(&mut mgr);
    assert_eq!(mgr.session().status, GameStatus::GameOver);
    // The Game Over screen stays up for the respawn delay.
    for _ in 0..20 {
        let out = mgr.session_mut().step(&idle(), 0.1);
        mgr.process_events(&out.events, 0.1);
    }
    assert_eq!(
        mgr.session().status,
        GameStatus::GameOver,
        "still Game Over after 2.0 s"
    );
    for _ in 0..6 {
        let out = mgr.session_mut().step(&idle(), 0.1);
        mgr.process_events(&out.events, 0.1);
    }
    assert_eq!(
        mgr.session().status,
        GameStatus::Playing,
        "respawned after the delay"
    );
    assert_eq!(
        mgr.current_level().id,
        "b",
        "respawn must not go back to level a"
    );
    assert_eq!(mgr.progress.respawns, respawns_before + 1);

    die(&mut mgr);
    for _ in 0..30 {
        let out = mgr.session_mut().step(&idle(), 0.1);
        mgr.process_events(&out.events, 0.1);
    }
    assert_eq!(
        mgr.progress.respawns,
        respawns_before + 2,
        "the respawn count keeps counting"
    );
}

/// Two cells joined by a closed door on the east edge of the west cell.
fn door_world(
    door: DoorSpawnDef,
    extra_actors: Vec<ActorSpawnDef>,
    spawn: Pose,
) -> (World, CellId, CellId) {
    let mut b = WorldBuilder::new();
    let r = room(&mut b, 2, 1, 0.0);
    let (west, east) = (r.at(0, 0), r.at(1, 0));
    b.set_kind(
        west,
        0,
        if door.open {
            door.open_kind
        } else {
            door.closed_kind
        },
    );
    let world = b.finish(LevelMeta {
        spawn,
        doors: vec![door],
        actors: extra_actors,
        ..LevelMeta::default()
    });
    (world, west, east)
}

fn door(cell: CellId, locked: bool, key: Option<&str>) -> DoorSpawnDef {
    DoorSpawnDef {
        id: "gate".into(),
        cell,
        edge: 0,
        locked,
        open: false,
        required_item: key.map(str::to_string),
        open_kind: EdgeKind::Wide,
        closed_kind: EdgeKind::Wall,
    }
}

#[test]
fn a_nearby_crate_does_not_steal_the_interact_key_from_a_door() {
    // Cell 0 is the west cell of the first patch.
    let crate_def = actor_def(
        "crate_1",
        Pose::new(0, 0.2, 0.5, 0.0),
        Some("cargo_crate"),
        None,
    );
    let (world, _, _) = door_world(
        door(0, false, None),
        vec![crate_def],
        Pose::new(0, 0.6, 0.5, 0.0),
    );
    let mut s = session(world);
    let out = s.step(&interact(), DT);
    assert!(
        out.events.contains(&GameEvent::DoorOpened {
            door_id: "gate".into()
        }),
        "looking at the door, E must open it, got {:?}",
        out.events
    );
}

#[test]
fn a_door_opens_from_either_side() {
    let (world, _, east) = door_world(
        door(0, false, None),
        Vec::new(),
        Pose::new(1, 0.4, 0.5, std::f32::consts::PI),
    );
    let mut s = session(world);
    assert_eq!(s.player.pose.cell, east);
    let out = s.step(&interact(), DT);
    assert!(out.events.contains(&GameEvent::DoorOpened {
        door_id: "gate".into()
    }));
    assert!(door_open(&s, "gate"));
}

#[test]
fn a_locked_door_without_a_key_item_stays_locked_until_a_rule_unlocks_it() {
    let (world, _, _) = door_world(door(0, true, None), Vec::new(), Pose::new(0, 0.6, 0.5, 0.0));
    let mut s = session(world);
    s.step(&interact(), DT);
    assert!(
        !door_open(&s, "gate"),
        "a locked door with no key item must not open on E"
    );
    s.doors[0].def.locked = false; // what an UnlockDoor rule does
    s.step(&idle(), DT);
    s.step(&interact(), DT);
    assert!(door_open(&s, "gate"));
}

#[test]
fn a_destroyed_barrel_on_a_raised_floor_explodes_at_its_own_height() {
    let mut b = WorldBuilder::new();
    let r = room(&mut b, 3, 1, 1.0);
    let barrel = actor_def(
        "barrel",
        Pose::new(r.at(0, 0), 0.5, 0.5, 0.0),
        Some("explosive_barrel"),
        None,
    );
    let world = b.finish(LevelMeta {
        spawn: Pose::new(r.at(2, 0), 0.8, 0.5, 0.0),
        actors: vec![barrel],
        ..LevelMeta::default()
    });
    let mut s = session(world);
    s.physics.spawn_projectile(bolt(
        "player",
        r.at(0, 0),
        0.05,
        0.5,
        1.3,
        [6.0, 0.0, 0.0],
        100.0,
    ));
    let ev = run(&mut s, &idle(), 0.5);
    let blast_z = ev
        .iter()
        .find_map(|e| match e {
            GameEvent::Explosion { pos, .. } => Some(pos[2]),
            _ => None,
        })
        .expect("the barrel must explode");
    assert!(
        blast_z > 1.2,
        "blast centre must be above the raised floor (1.0), got {blast_z}"
    );
}

#[test]
fn a_pacified_chaser_stops_attacking() {
    let mut b = WorldBuilder::new();
    let r = room(&mut b, 2, 1, 0.0);
    let npc = npc_def(
        "brute",
        Pose::new(r.at(0, 0), 0.5, 0.5, 0.0),
        NpcBehavior::ChaseHostile,
        NpcDisposition::Friendly,
    );
    let world = b.finish(LevelMeta {
        spawn: Pose::new(r.at(0, 0), 0.92, 0.5, 0.0),
        npcs: vec![npc],
        ..LevelMeta::default()
    });
    let mut s = session(world);
    run(&mut s, &idle(), 3.0);
    assert_eq!(s.player.health, 100.0);
}

#[test]
fn an_explosion_defeats_a_hostile_npc_in_range() {
    let mut b = WorldBuilder::new();
    let r = room(&mut b, 3, 1, 0.0);
    let mut npc = npc_def(
        "raider",
        Pose::new(r.at(0, 0), 0.5, 0.5, 0.0),
        NpcBehavior::Idle,
        NpcDisposition::Hostile,
    );
    npc.health = 50.0;
    let world = b.finish(LevelMeta {
        spawn: Pose::new(r.at(2, 0), 0.8, 0.5, 0.0),
        npcs: vec![npc],
        ..LevelMeta::default()
    });
    let mut s = session(world);
    let (mut ev, mut dirty, mut snd) = (Vec::new(), Vec::new(), Vec::<SoundAt>::new());
    s.trigger_explosion(
        r.at(0, 0),
        [0.7, 0.5, 0.4],
        2.0,
        5.0,
        35.0,
        &mut ev,
        &mut dirty,
        &mut snd,
    );
    assert!(
        ev.contains(&GameEvent::NpcDefeated {
            npc_id: "raider".into()
        }),
        "{ev:?}"
    );
    assert!(!s.npcs[0].alive);
}

#[test]
fn thrown_orbs_are_capped_and_expire() {
    let mut b = WorldBuilder::new();
    let r = room(&mut b, 4, 4, 0.0);
    let world = b.finish(LevelMeta {
        spawn: Pose::new(r.at(1, 1), 0.5, 0.5, 0.0),
        ..LevelMeta::default()
    });
    let mut s = session(world);
    let throw = PlayerInput {
        throw_prop: true,
        ..PlayerInput::default()
    };
    let orbs = |s: &GameSession| {
        s.physics
            .bodies
            .iter()
            .filter(|b| b.tag == "bouncy_orb")
            .count()
    };
    for _ in 0..30 {
        s.step(&throw, 0.1);
        s.step(&idle(), 0.1);
        s.step(&idle(), 0.1);
        s.step(&idle(), 0.1);
        assert!(orbs(&s) <= s.max_thrown_orbs);
    }
    assert_eq!(orbs(&s), s.max_thrown_orbs);
    for _ in 0..140 {
        s.step(&idle(), 0.1);
    }
    assert_eq!(orbs(&s), 0, "orbs must expire");
}

#[test]
fn a_repeatable_item_rule_fires_once_per_pickup_not_every_frame() {
    let mut b = WorldBuilder::new();
    let r = room(&mut b, 2, 2, 0.0);
    let world = b.finish(LevelMeta {
        spawn: Pose::new(r.at(0, 0), 0.5, 0.5, 0.0),
        rules: vec![rule(
            "ding_on_key",
            false,
            RuleCondition::OnItemCollected { item: "key".into() },
            vec![RuleAction::PlaySfx {
                slug: "ding".into(),
            }],
        )],
        ..LevelMeta::default()
    });
    let mut s = session(world);
    run(&mut s, &idle(), 0.1);
    s.collected_items.insert("key".into());
    run(&mut s, &idle(), 0.5);
    assert_eq!(
        count_sfx(&s, "ding"),
        1,
        "the rule fires when the key arrives, not every frame"
    );
    s.collected_items.remove("key");
    run(&mut s, &idle(), 0.1);
    s.collected_items.insert("key".into());
    run(&mut s, &idle(), 0.1);
    assert_eq!(
        count_sfx(&s, "ding"),
        2,
        "a repeatable rule fires again on the next pickup"
    );
}

fn talker(choices: Vec<DialogueChoiceDef>) -> NpcSpawnDef {
    let mut n = npc_def(
        "sage",
        Pose::new(0, 0.5, 0.5, 0.0),
        NpcBehavior::Idle,
        NpcDisposition::Friendly,
    );
    n.dialogue = vec![
        DialogueNodeDef {
            id: "root".into(),
            text: "Hello".into(),
            choices,
        },
        DialogueNodeDef {
            id: "second".into(),
            text: "More".into(),
            choices: Vec::new(),
        },
    ];
    n
}

fn choice(
    label: &str,
    need: Option<&str>,
    next: Option<&str>,
    actions: Vec<RuleAction>,
) -> DialogueChoiceDef {
    DialogueChoiceDef {
        label: label.into(),
        next_node: next.map(str::to_string),
        require_item: need.map(str::to_string),
        actions,
    }
}

fn talk_world(npc: NpcSpawnDef, rules: Vec<EventRuleDef>) -> World {
    let mut b = WorldBuilder::new();
    let r = room(&mut b, 3, 1, 0.0);
    b.finish(LevelMeta {
        spawn: Pose::new(r.at(1, 0), 0.5, 0.5, 0.0),
        npcs: vec![npc],
        rules,
        ..LevelMeta::default()
    })
}

#[test]
fn a_dialogue_choice_made_with_the_interact_key_fires_its_rule_once() {
    let npc = talker(vec![choice("Yes", None, None, Vec::new())]);
    let world = talk_world(
        npc,
        vec![rule(
            "on_yes",
            false,
            RuleCondition::OnDialogueChoice {
                npc_id: "sage".into(),
                choice_label: "Yes".into(),
            },
            vec![RuleAction::PlaySfx {
                slug: "ding".into(),
            }],
        )],
    );
    let mut s = session(world);
    assert!(s.open_npc_dialogue("sage", None));
    s.step(&interact(), DT);
    assert_eq!(count_sfx(&s, "ding"), 1);
}

#[test]
fn interact_skips_a_locked_first_choice() {
    let npc = talker(vec![
        choice("Pay", Some("gold"), None, Vec::new()),
        choice(
            "Ask",
            None,
            None,
            vec![RuleAction::GiveItem {
                item: "asked".into(),
            }],
        ),
    ]);
    let mut s = session(talk_world(npc, Vec::new()));
    s.open_npc_dialogue("sage", None);
    s.step(&interact(), DT);
    assert!(
        s.collected_items.contains("asked"),
        "E must take the first available choice"
    );
    assert!(s.active_npc_dialogue.is_none());
}

#[test]
fn an_unknown_next_node_ends_the_conversation() {
    let npc = talker(vec![choice("Go on", None, Some("typo_node"), Vec::new())]);
    let mut s = session(talk_world(npc, Vec::new()));
    s.open_npc_dialogue("sage", None);
    s.select_dialogue_choice(0);
    assert!(
        s.active_npc_dialogue.is_none(),
        "a missing next node must end the dialogue"
    );
    assert!(s.setup_warnings.iter().any(|w| w.contains("typo_node")));
}

#[test]
fn an_open_npc_dialogue_rule_emits_npc_talked() {
    let npc = talker(Vec::new());
    let world = talk_world(
        npc,
        vec![
            rule(
                "greet",
                true,
                RuleCondition::OnLevelStart,
                vec![RuleAction::OpenNpcDialogue {
                    npc_id: "sage".into(),
                    node_id: None,
                }],
            ),
            rule(
                "met",
                true,
                RuleCondition::OnNpcTalked {
                    npc_id: "sage".into(),
                },
                vec![RuleAction::GiveItem {
                    item: "met_sage".into(),
                }],
            ),
        ],
    );
    let mut s = session(world);
    let out = s.step(&idle(), DT);
    assert!(out.events.contains(&GameEvent::NpcTalked {
        npc_id: "sage".into()
    }));
    assert!(s.collected_items.contains("met_sage"));
}

#[test]
fn a_close_door_rule_closes_an_open_door_on_both_sides() {
    let mut d = door(0, false, None);
    d.open = true;
    let (mut world, west, east) = door_world(d, Vec::new(), Pose::new(0, 0.3, 0.5, 0.0));
    world.meta.rules = vec![rule(
        "shut",
        true,
        RuleCondition::OnItemCollected {
            item: "lever".into(),
        },
        vec![RuleAction::CloseDoor {
            door_id: "gate".into(),
        }],
    )];
    let mut s = session(world);
    assert!(door_open(&s, "gate"));
    s.collected_items.insert("lever".into());
    let out = s.step(&idle(), DT);
    assert!(!s.doors[0].def.open);
    assert_eq!(s.world.cell(west).edges[0].kind, EdgeKind::Wall);
    assert_eq!(s.world.cell(east).edges[2].kind, EdgeKind::Wall);
    assert!(out.dirty_cells.contains(&west));
}

#[test]
fn opening_a_door_on_a_one_way_portal_leaves_the_far_cell_alone() {
    let mut b = WorldBuilder::new();
    let a = room(&mut b, 1, 1, 0.0).at(0, 0);
    let bb = room(&mut b, 1, 1, 0.0).at(0, 0);
    let c = room(&mut b, 1, 1, 0.0).at(0, 0);
    // B's west edge and C's east edge are glued to each other (both closed walls).
    b.link(bb, 2, c, 0, EdgeKind::Wall);
    let mut world = b.finish(LevelMeta {
        spawn: Pose::new(a, 0.3, 0.5, 0.0),
        doors: vec![door(a, false, None)],
        ..LevelMeta::default()
    });
    // A's east edge leads one way into B's west edge, whose own gluing goes to C.
    let mut one_way = world.cell(c).edges[0];
    one_way.to = bb;
    one_way.to_edge = 2;
    world.cell_mut(a).edges[0] = one_way;
    let mut s = session(world);
    assert_eq!(s.world.cell(a).edges[0].to, bb);
    assert_eq!(s.world.cell(bb).edges[2].to, c);
    let (mut ev, mut dirty) = (Vec::new(), Vec::new());
    assert!(s.open_door("gate", &mut ev, &mut dirty));
    assert_eq!(s.world.cell(a).edges[0].kind, EdgeKind::Wide);
    assert_eq!(
        s.world.cell(bb).edges[2].kind,
        EdgeKind::Wall,
        "B's edge belongs to another gluing"
    );
}

#[test]
fn a_guard_walks_back_to_its_post() {
    let mut b = WorldBuilder::new();
    let r = room(&mut b, 8, 1, 0.0);
    let guard = npc_def(
        "guard",
        Pose::new(r.at(7, 0), 0.5, 0.5, 0.0),
        NpcBehavior::GuardPost,
        NpcDisposition::Neutral,
    );
    let world = b.finish(LevelMeta {
        spawn: Pose::new(r.at(0, 0), 0.2, 0.5, 0.0),
        npcs: vec![guard],
        ..LevelMeta::default()
    });
    let mut s = session(world);
    s.npcs[0].pose = Pose::new(r.at(6, 0), 0.3, 0.3, 0.0);
    run(&mut s, &idle(), 4.0);
    let g = &s.npcs[0];
    assert_eq!(g.pose.cell, r.at(7, 0));
    assert!(
        (g.pose.x - 0.5).hypot(g.pose.y - 0.5) < 0.15,
        "guard back home at ({:.2},{:.2})",
        g.pose.x,
        g.pose.y
    );
}

#[test]
fn a_wandering_npc_covers_similar_ground_at_30_and_60_fps() {
    let travelled = |dt: f32| {
        let mut b = WorldBuilder::new();
        let r = room(&mut b, 15, 15, 0.0);
        let npc = npc_def(
            "stroller",
            Pose::new(r.at(7, 7), 0.5, 0.5, 0.0),
            NpcBehavior::Wander,
            NpcDisposition::Neutral,
        );
        let world = b.finish(LevelMeta {
            spawn: Pose::new(r.at(0, 0), 0.5, 0.5, 0.0),
            npcs: vec![npc],
            ..LevelMeta::default()
        });
        let mut s = session(world);
        let pos = |s: &GameSession| {
            let c = s.npcs[0].pose.cell - r.base;
            (
                (c % 15) as f32 + s.npcs[0].pose.x,
                (c / 15) as f32 + s.npcs[0].pose.y,
            )
        };
        let mut last = pos(&s);
        let mut total = 0.0;
        for _ in 0..(30.0 / dt).round() as usize {
            s.step(&idle(), dt);
            let p = pos(&s);
            total += (p.0 - last.0).hypot(p.1 - last.1);
            last = p;
        }
        total
    };
    let d60 = travelled(1.0 / 60.0);
    let d30 = travelled(1.0 / 30.0);
    let ratio = d60 / d30;
    assert!(
        (0.8..1.25).contains(&ratio),
        "60 fps walked {d60:.2}, 30 fps walked {d30:.2}"
    );
}

#[test]
fn an_npc_placed_outside_the_world_is_disabled_with_a_warning_instead_of_panicking() {
    let mut b = WorldBuilder::new();
    let r = room(&mut b, 2, 1, 0.0);
    let lost = npc_def(
        "lost",
        Pose::new(999, 0.5, 0.5, 0.0),
        NpcBehavior::Wander,
        NpcDisposition::Neutral,
    );
    let world = b.finish(LevelMeta {
        spawn: Pose::new(r.at(0, 0), 0.5, 0.5, 0.0),
        npcs: vec![lost],
        ..LevelMeta::default()
    });
    let mut s = session(world);
    run(&mut s, &idle(), 0.2);
    let _ = s.build_visual_entities();
    assert!(!s.npcs[0].alive);
    assert!(s.setup_warnings.iter().any(|w| w.contains("lost")));
}

#[test]
fn a_constraint_on_a_static_prop_gives_it_a_dynamic_body() {
    let mut b = WorldBuilder::new();
    let r = room(&mut b, 2, 1, 0.0);
    let lamp = actor_def("lamp", Pose::new(r.at(0, 0), 0.5, 0.5, 0.0), None, None);
    let world = b.finish(LevelMeta {
        spawn: Pose::new(r.at(1, 0), 0.5, 0.5, 0.0),
        actors: vec![lamp],
        constraints: vec![ConstraintDef {
            id: "chain".into(),
            kind: ConstraintKind::DistanceRope,
            actor_a: "lamp".into(),
            actor_b: None,
            anchor_cell: r.at(0, 0),
            anchor_pos: [0.5, 0.5, 2.2],
            rest_length: 0.8,
            stiffness: 0.9,
            damping: 0.3,
            break_force: 0.0,
            axis: [0.0, 0.0, 1.0],
        }],
        ..LevelMeta::default()
    });
    let mut s = session(world);
    assert!(s.setup_warnings.is_empty(), "{:?}", s.setup_warnings);
    let body = s.physics.body_by_actor("lamp").unwrap();
    assert!(
        body.inv_mass() > 0.0,
        "a constrained prop must be able to move"
    );
    run(&mut s, &idle(), 1.0);
    let lamp_body = s.physics.body_by_actor("lamp").unwrap();
    assert!(
        lamp_body.z > 0.5,
        "the rope must hold the lamp up, z = {}",
        lamp_body.z
    );
}

// ---------------------------------------------------------------------------------------------
// Issue 6: combat tuning
// ---------------------------------------------------------------------------------------------

#[test]
fn npc_melee_damage_and_attack_interval_come_from_its_tuning() {
    let mut b = WorldBuilder::new();
    let r = room(&mut b, 2, 1, 0.0);
    let mut npc = npc_def(
        "brute",
        Pose::new(r.at(0, 0), 0.5, 0.5, 0.0),
        NpcBehavior::ChaseHostile,
        NpcDisposition::Hostile,
    );
    npc.tuning.melee_damage = 30.0;
    npc.tuning.attack_interval = 0.5;
    npc.move_speed = 0.2;
    let world = b.finish(LevelMeta {
        spawn: Pose::new(r.at(0, 0), 0.92, 0.5, 0.0),
        npcs: vec![npc],
        ..LevelMeta::default()
    });
    let mut s = session(world);
    s.player.health = 1000.0;
    for _ in 0..24 {
        s.step(&idle(), 0.05);
    }
    assert_eq!(
        1000.0 - s.player.health,
        90.0,
        "three 30-point hits in 1.2 s"
    );
}

#[test]
fn the_particle_budget_and_npc_hitbox_size_are_configurable() {
    let mut b = WorldBuilder::new();
    let r = room(&mut b, 2, 1, 0.0);
    let mut boss = npc_def(
        "boss",
        Pose::new(r.at(1, 0), 0.5, 0.5, 0.0),
        NpcBehavior::Idle,
        NpcDisposition::Hostile,
    );
    boss.scale = 3.0;
    boss.tuning.hitbox_radius = Some(0.6);
    boss.tuning.hitbox_height = Some(2.4);
    let world = b.finish(LevelMeta {
        spawn: Pose::new(r.at(0, 0), 0.3, 0.5, 0.0),
        npcs: vec![boss],
        ..LevelMeta::default()
    });
    let mut s = session(world);
    let body = s.physics.body_by_actor("npc:boss").unwrap();
    assert_eq!(body.shape.radius_xy(), 0.6);
    assert_eq!(body.shape.height(), 2.4);

    s.particle_budget = 200;
    let (mut ev, mut dirty, mut snd) = (Vec::new(), Vec::new(), Vec::<SoundAt>::new());
    for _ in 0..4 {
        s.trigger_explosion(
            r.at(0, 0),
            [0.5, 0.5, 0.3],
            0.5,
            1.0,
            0.0,
            &mut ev,
            &mut dirty,
            &mut snd,
        );
    }
    assert!(
        s.particles.len() > 48,
        "budget 200 must allow more than 48 particles"
    );
    assert_eq!(s.player.health, 100.0, "explosion_damage 0 must not hurt");
}

// ---------------------------------------------------------------------------------------------
// Issue 8: runtime cell refresh and NPC spawns
// ---------------------------------------------------------------------------------------------

#[test]
fn refresh_cells_repacks_and_reports_cells_on_the_next_step() {
    let mut b = WorldBuilder::new();
    let r = room(&mut b, 3, 1, 0.0);
    let world = b.finish(LevelMeta {
        spawn: Pose::new(r.at(0, 0), 0.5, 0.5, 0.0),
        ..LevelMeta::default()
    });
    let mut s = session(world);
    s.step(&idle(), DT);
    let c = r.at(2, 0);
    s.world.cell_mut(c).floor_mat = mat::GLACIER_ICE;
    let before = s.gpu_cells[c as usize];
    s.refresh_cells(&[c]);
    assert_ne!(s.gpu_cells[c as usize], before, "the cell must be repacked");
    assert_eq!(
        s.gpu_cells[c as usize],
        manifold_core::gpu::pack_cell(&s.world, &s.light_bake, c)
    );
    let out = s.step(&idle(), DT);
    assert!(out.dirty_cells.contains(&c));
    assert!(
        !s.step(&idle(), DT).dirty_cells.contains(&c),
        "reported once"
    );
}

#[test]
fn spawn_npc_adds_a_live_npc_with_a_hitbox_mid_game() {
    let mut b = WorldBuilder::new();
    let r = room(&mut b, 3, 1, 0.0);
    let world = b.finish(LevelMeta {
        spawn: Pose::new(r.at(0, 0), 0.5, 0.5, 0.0),
        ..LevelMeta::default()
    });
    let mut s = session(world);
    run(&mut s, &idle(), 0.1);
    let npc = s.spawn_npc(&npc_def(
        "reinforcement",
        Pose::new(r.at(2, 0), 0.5, 0.5, 0.0),
        NpcBehavior::FollowPlayer,
        NpcDisposition::Friendly,
    ));
    npc.health = 42.0;
    run(&mut s, &idle(), 1.0);
    let n = s.npcs.iter().find(|n| n.id == "reinforcement").unwrap();
    assert!(n.alive && n.health == 42.0);
    assert!(s.physics.body_by_actor("npc:reinforcement").is_some());
    assert!(
        n.pose.cell != r.at(2, 0) || n.pose.x < 0.5,
        "the follower must move towards the player"
    );
}

// ---------------------------------------------------------------------------------------------
// Issue 10: ranged and flying NPCs
// ---------------------------------------------------------------------------------------------

fn ranged(id: &str, pose: Pose) -> NpcSpawnDef {
    let mut n = npc_def(id, pose, NpcBehavior::Ranged, NpcDisposition::Hostile);
    n.sight_range = 16.0;
    n
}

#[test]
fn a_ranged_npc_with_line_of_sight_fires_and_its_bolt_reaches_the_player_through_a_portal() {
    // Corridor A (3x1, running east) glued at its east end to the south edge of corridor B
    // (1x3, running north): a 90 degree turn the bolt must follow.
    let mut b = WorldBuilder::new();
    let a = room(&mut b, 3, 1, 0.0);
    let c = room(&mut b, 1, 3, 0.0);
    b.link(a.at(2, 0), 0, c.at(0, 0), 3, EdgeKind::Open);
    let mut sniper = ranged("sniper", Pose::new(a.at(0, 0), 0.5, 0.5, 0.0));
    sniper.tuning.ranged_range = 8.0; // hold position and shoot
    let world = b.finish(LevelMeta {
        spawn: Pose::new(c.at(0, 2), 0.5, 0.5, -std::f32::consts::FRAC_PI_2),
        npcs: vec![sniper],
        ..LevelMeta::default()
    });
    let mut s = session(world);
    let mut fired = false;
    for _ in 0..(2.0 / DT) as usize {
        s.step(&idle(), DT);
        fired |= !s.physics.projectiles.is_empty();
        if s.player.health < 100.0 {
            break;
        }
    }
    assert!(fired, "the ranged NPC must fire");
    assert_eq!(
        s.player.health, 90.0,
        "one 10-point bolt must reach the player through the portal"
    );
    assert!(
        s.hud
            .message
            .clone()
            .unwrap_or_default()
            .contains("NPC SNIPER")
    );
}

#[test]
fn a_ranged_npc_without_line_of_sight_does_not_fire() {
    // 2x2 room with a pillar on the centre corner: the diagonal between (0,0) and (1,1) is blocked.
    let mut b = WorldBuilder::new();
    let r = room(&mut b, 2, 2, 0.0);
    b.pillar(r.at(0, 0), 1);
    let mut sniper = ranged("sniper", Pose::new(r.at(1, 1), 0.5, 0.5, 0.0));
    sniper.tuning.chase_cells = 0; // stay put
    let world = b.finish(LevelMeta {
        spawn: Pose::new(r.at(0, 0), 0.5, 0.5, 0.0),
        npcs: vec![sniper],
        ..LevelMeta::default()
    });
    let mut s = session(world);
    for _ in 0..(3.0 / DT) as usize {
        s.step(&idle(), DT);
        assert!(
            s.physics.projectiles.is_empty(),
            "no shot without a line of sight"
        );
    }
    assert_eq!(s.player.health, 100.0);
}

#[test]
fn a_hovering_ranged_npc_fires_from_its_drawn_height() {
    let mut b = WorldBuilder::new();
    let r = room(&mut b, 4, 1, 0.0);
    let mut drone = ranged("drone", Pose::new(r.at(0, 0), 0.5, 0.5, 0.0));
    drone.tuning.hover = 1.2;
    drone.tuning.ranged_range = 8.0;
    let world = b.finish(LevelMeta {
        spawn: Pose::new(r.at(3, 0), 0.5, 0.5, 0.0),
        npcs: vec![drone],
        ..LevelMeta::default()
    });
    let mut s = session(world);
    s.step(&idle(), DT);
    let p = s
        .physics
        .projectiles
        .first()
        .expect("the drone fires at once");
    let feet = s.npcs[0].z_offset;
    assert!(feet > 1.1, "hovering at {feet}");
    assert!(
        p.z > 1.2 + 0.3,
        "the bolt starts at the drone's height, z = {}",
        p.z
    );
    assert!(p.vel[2] < 0.0, "and aims down at the player");
}

// ---------------------------------------------------------------------------------------------
// Issue 12: positional sound effects
// ---------------------------------------------------------------------------------------------

#[test]
fn play_sfx_at_pans_left_and_right_and_is_silent_behind_a_sealed_wall() {
    let mut b = WorldBuilder::new();
    let r = room(&mut b, 3, 3, 0.0);
    let sealed = room(&mut b, 1, 1, 0.0).at(0, 0);
    let world = b.finish(LevelMeta {
        // Facing east (+x): north (+y) is to the left, south is to the right.
        spawn: Pose::new(r.at(1, 1), 0.5, 0.5, 0.0),
        ..LevelMeta::default()
    });
    let mut s = session(world);
    assert!(s.play_sfx_at(r.at(1, 2), [0.5, 0.5, 0.5], "chime_left", 0.8));
    assert!(s.play_sfx_at(r.at(1, 0), [0.5, 0.5, 0.5], "chime_right", 0.6));
    assert!(!s.play_sfx_at(sealed, [0.5, 0.5, 0.5], "chime_sealed", 1.0));
    let q = &s.queued_positional_sfx;
    assert_eq!(q.len(), 2);
    assert_eq!(q[0].slug, "chime_left");
    assert!(
        q[0].pan < -0.9 && (q[0].distance - 1.0).abs() < 1e-3,
        "{:?}",
        q[0]
    );
    assert_eq!(q[0].gain, 0.8);
    assert_eq!(q[1].slug, "chime_right");
    assert!(
        q[1].pan > 0.9 && (q[1].distance - 1.0).abs() < 1e-3,
        "{:?}",
        q[1]
    );
}

// ---------------------------------------------------------------------------------------------
// Issue 9: runtime portals
// ---------------------------------------------------------------------------------------------

/// Room A (3x1, floor 0) and room B (2x1, floor 0.5), not connected. Player in A's middle cell
/// facing east, a crate resting in the cell next to the portal cell.
fn portal_rooms(
    npcs: Vec<NpcSpawnDef>,
    player_in_b: bool,
) -> (
    World,
    manifold_core::builder::Patch,
    manifold_core::builder::Patch,
) {
    let mut b = WorldBuilder::new();
    let a = room(&mut b, 3, 1, 0.0);
    let bp = room(&mut b, 2, 1, 0.5);
    let spawn = if player_in_b {
        Pose::new(bp.at(1, 0), 0.5, 0.5, 0.0)
    } else {
        Pose::new(a.at(1, 0), 0.5, 0.5, 0.0)
    };
    let crate_def = actor_def(
        "crate_1",
        Pose::new(a.at(1, 0), 0.15, 0.8, 0.0),
        Some("cargo_crate"),
        None,
    );
    let world = b.finish(LevelMeta {
        spawn,
        npcs,
        actors: vec![crate_def],
        ..LevelMeta::default()
    });
    (world, a, bp)
}

#[test]
fn the_player_walks_through_an_opened_portal_and_arrives_at_the_right_height() {
    let (world, a, bp) = portal_rooms(Vec::new(), false);
    let mut s = session(world);
    s.open_portal((a.at(2, 0), 0), (bp.at(0, 0), 2), EdgeKind::Door)
        .unwrap();
    let walk = PlayerInput {
        move_forward: 1.0,
        ..PlayerInput::default()
    };
    run(&mut s, &walk, 2.5);
    assert!(
        s.player.pose.cell == bp.at(0, 0) || s.player.pose.cell == bp.at(1, 0),
        "player must be in room B, is in cell {}",
        s.player.pose.cell
    );
    assert!(
        (s.player.phys.z - 0.5).abs() < 0.03,
        "feet on B's floor, z = {}",
        s.player.phys.z
    );
}

#[test]
fn a_plasma_bolt_fired_through_an_open_portal_crosses_it() {
    let (world, a, bp) = portal_rooms(Vec::new(), false);
    let mut s = session(world);
    s.open_portal((a.at(2, 0), 0), (bp.at(0, 0), 2), EdgeKind::Door)
        .unwrap();
    let fire = PlayerInput {
        fire: true,
        ..PlayerInput::default()
    };
    s.step(&fire, DT);
    let mut crossed = false;
    for _ in 0..40 {
        s.step(&idle(), DT);
        crossed |= s
            .physics
            .projectiles
            .iter()
            .any(|p| p.pose.cell == bp.at(0, 0) || p.pose.cell == bp.at(1, 0));
    }
    assert!(crossed, "the bolt must fly through the portal into room B");
}

#[test]
fn a_following_npc_paths_through_an_open_portal() {
    let follower = |a: &manifold_core::builder::Patch| {
        npc_def(
            "buddy",
            Pose::new(a.at(0, 0), 0.5, 0.5, 0.0),
            NpcBehavior::FollowPlayer,
            NpcDisposition::Friendly,
        )
    };
    // Without a portal the rooms are not connected and the follower cannot reach the player.
    let probe = portal_rooms(Vec::new(), true).1;
    let (world, a, bp) = portal_rooms(vec![follower(&probe)], true);
    let mut closed = session(world.clone());
    run(&mut closed, &idle(), 3.0);
    assert!(
        closed.npcs[0].pose.cell < bp.base,
        "no path without the portal"
    );

    let mut s = session(world);
    s.open_portal((a.at(2, 0), 0), (bp.at(0, 0), 2), EdgeKind::Door)
        .unwrap();
    run(&mut s, &idle(), 6.0);
    assert!(
        s.npcs[0].pose.cell >= bp.base,
        "the follower must walk through the portal, is in cell {}",
        s.npcs[0].pose.cell
    );
}

#[test]
fn closing_a_portal_restores_the_world_exactly_and_reports_dirty_cells() {
    let (world, a, bp) = portal_rooms(Vec::new(), false);
    let mut s = session(world);
    run(&mut s, &idle(), 2.0);
    let crate_body = s.physics.body_by_actor("crate_1").unwrap().id;
    assert!(
        s.physics.body(crate_body).unwrap().sleeping,
        "crate settles first"
    );
    let before = s.world.clone();

    let h = s
        .open_portal((a.at(2, 0), 0), (bp.at(0, 0), 2), EdgeKind::Door)
        .unwrap();
    assert!(
        !s.physics.body(crate_body).unwrap().sleeping,
        "opening wakes bodies next to the portal"
    );
    let out = s.step(&idle(), DT);
    for c in [a.at(2, 0), bp.at(0, 0)] {
        assert!(out.dirty_cells.contains(&c), "opening must dirty cell {c}");
    }
    assert_ne!(s.world, before);

    s.close_portal(h).unwrap();
    assert_eq!(s.world, before, "closing must restore the world exactly");
    let out = s.step(&idle(), DT);
    for c in [a.at(2, 0), bp.at(0, 0)] {
        assert!(out.dirty_cells.contains(&c), "closing must dirty cell {c}");
    }
}

#[test]
fn a_portal_cannot_be_opened_on_a_door_edge() {
    let mut b = WorldBuilder::new();
    let r = room(&mut b, 2, 1, 0.0);
    let far = room(&mut b, 1, 1, 0.0).at(0, 0);
    let (west, east) = (r.at(0, 0), r.at(1, 0));
    b.set_kind(west, 0, EdgeKind::Wall);
    let world = b.finish(LevelMeta {
        spawn: Pose::new(west, 0.5, 0.5, 0.0),
        doors: vec![door(west, false, None)],
        ..LevelMeta::default()
    });
    let mut s = session(world);
    let before = s.world.clone();
    let err = s
        .open_portal((west, 0), (far, 2), EdgeKind::Door)
        .unwrap_err();
    assert!(err.contains("door"), "{err}");
    let err = s
        .open_portal((far, 2), (east, 2), EdgeKind::Door)
        .unwrap_err();
    assert!(
        err.contains("door"),
        "the door's other face is refused too: {err}"
    );
    assert_eq!(s.world, before);
}

#[test]
fn two_portals_open_at_once_close_in_either_order() {
    let mut b = WorldBuilder::new();
    let cells: Vec<CellId> = (0..4).map(|_| room(&mut b, 1, 1, 0.0).at(0, 0)).collect();
    let world = b.finish(LevelMeta {
        spawn: Pose::new(cells[0], 0.5, 0.5, 0.0),
        ..LevelMeta::default()
    });
    let mut s = session(world);
    let original = s.world.clone();
    for close_first_one_first in [true, false] {
        let h1 = s
            .open_portal((cells[0], 0), (cells[1], 2), EdgeKind::Wide)
            .unwrap();
        let h2 = s
            .open_portal((cells[2], 0), (cells[3], 2), EdgeKind::Door)
            .unwrap();
        assert!(
            s.open_portal((cells[0], 0), (cells[3], 1), EdgeKind::Door)
                .is_err(),
            "an edge already used by an open portal is refused"
        );
        let stale = if close_first_one_first {
            s.close_portal(h1.clone()).unwrap();
            s.close_portal(h2).unwrap();
            h1
        } else {
            s.close_portal(h2.clone()).unwrap();
            s.close_portal(h1).unwrap();
            h2
        };
        assert_eq!(s.world, original);
        assert!(
            s.close_portal(stale).is_err(),
            "a closed portal's handle is stale"
        );
    }
}

#[test]
fn portal_target_returns_the_wall_in_view_and_refuses_doors_and_openings() {
    let (world, a, bp) = portal_rooms(Vec::new(), false);
    let mut s = session(world);
    // Facing east down room A: its far east wall is 1.5 cells away.
    assert_eq!(s.portal_target(3.0), Some((a.at(2, 0), 0)));
    assert_eq!(s.portal_target(1.0), None, "out of range");
    s.open_portal((a.at(2, 0), 0), (bp.at(0, 0), 2), EdgeKind::Door)
        .unwrap();
    assert_ne!(
        s.portal_target(3.0),
        Some((a.at(2, 0), 0)),
        "an open portal is not a wall"
    );

    let (world, _, _) = door_world(
        door(0, false, None),
        Vec::new(),
        Pose::new(0, 0.6, 0.5, 0.0),
    );
    let s = session(world);
    assert_eq!(
        s.portal_target(2.0),
        None,
        "a closed door cannot take a portal"
    );
}

#[test]
fn a_styled_portal_colours_each_mouth_and_closing_restores_the_walls() {
    use manifold_gameplay::PortalStyle;

    let mut b = WorldBuilder::new();
    let cells: Vec<CellId> = (0..2).map(|_| room(&mut b, 1, 1, 0.0).at(0, 0)).collect();
    let world = b.finish(LevelMeta {
        spawn: Pose::new(cells[0], 0.5, 0.5, 0.0),
        ..LevelMeta::default()
    });
    let mut s = session(world);
    let original = s.world.clone();
    let orange = [1.0, 0.43, 0.0];
    let blue = [0.0, 0.43, 1.0];

    let handle = s
        .open_portal_with(
            (cells[0], 0),
            (cells[1], 2),
            EdgeKind::Door,
            &PortalStyle::tinted(orange, blue, 2.0),
        )
        .unwrap();
    let tint_of = |s: &GameSession, c: CellId, e: usize| {
        s.world.cell(c).edges[e]
            .visuals
            .frame_tint
            .map(|t| (t.rgb, t.strength))
    };
    assert_eq!(tint_of(&s, cells[0], 0), Some((orange, 2.0)));
    assert_eq!(tint_of(&s, cells[1], 2), Some((blue, 2.0)));
    assert_eq!(
        tint_of(&s, cells[0], 1),
        None,
        "the other walls of the cell keep their look"
    );
    // The packed GPU cells carry the tint and are reported for upload on the next step.
    let packed = manifold_core::gpu::unpack_edge_visuals(&s.gpu_cells[cells[0] as usize], 0);
    assert!(packed.frame_tint.is_some());
    let out = s.step(&idle(), 1.0 / 60.0);
    assert!(out.dirty_cells.contains(&cells[0]) && out.dirty_cells.contains(&cells[1]));

    s.close_portal(handle).unwrap();
    assert_eq!(s.world, original, "closing restores the walls' previous look");
}
