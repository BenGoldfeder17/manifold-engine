//! NPC pathing: a hostile with line of sight must follow the walkable path round low props that
//! do not block the sight test (issue 29), also through rotated and mirrored portals.

use manifold_assets::AssetRegistry;
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::{mat, prop};
use manifold_core::view::PostProfile;
use manifold_core::world::{
    EdgeKind, LevelMeta, NpcBehavior, NpcDisposition, NpcRole, NpcSpawnDef, NpcTuning, Pose, World,
};
use manifold_gameplay::{GameSession, PlayerInput};

const DT: f32 = 1.0 / 60.0;

fn session(world: World) -> GameSession {
    GameSession::new(
        world,
        AssetRegistry::builtin_starter(),
        PostProfile::CleanModern,
    )
}

fn room(b: &mut WorldBuilder, w: u32, h: u32) -> manifold_core::builder::Patch {
    b.euclidean_room(w, h, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0)
}

/// The one local constructor of `NpcSpawnDef` in this file.
fn npc_def(id: &str, pose: Pose, behavior: NpcBehavior, tuning: NpcTuning) -> NpcSpawnDef {
    NpcSpawnDef {
        id: id.into(),
        name: format!("Npc {id}"),
        title: String::new(),
        faction: String::new(),
        role: NpcRole::Hostile,
        disposition: NpcDisposition::Hostile,
        behavior,
        pose,
        scale: 1.0,
        mesh_asset: "npc_guard".into(),
        health: 100.0,
        move_speed: 1.25,
        interact_radius: 1.85,
        sight_range: 8.0,
        waypoints: Vec::new(),
        greeting: String::new(),
        dialogue: Vec::new(),
        quest_id: None,
        quest_title: None,
        quest_objective: None,
        voice_sfx: None,
        portrait_color: [200, 200, 200],
        tuning,
    }
}

fn idle() -> PlayerInput {
    PlayerInput::default()
}

/// 3x3 room, a barricade in the middle cell between the NPC (west) and the player (east).
fn barricade_room(behavior: NpcBehavior, tuning: NpcTuning) -> (GameSession, [u32; 2]) {
    let mut b = WorldBuilder::new();
    let r = room(&mut b, 3, 3);
    b.cell_mut(r.at(1, 1)).prop = prop::BARRICADE;
    let npc = npc_def("brute", Pose::new(r.at(0, 1), 0.5, 0.5, 0.0), behavior, tuning);
    let world = b.finish(LevelMeta {
        spawn: Pose::new(r.at(2, 1), 0.5, 0.5, 0.0),
        npcs: vec![npc],
        ..LevelMeta::default()
    });
    let mut s = session(world);
    s.player.health = 10_000.0;
    (s, [r.at(0, 1), r.at(2, 1)])
}

#[test]
fn a_chasing_hostile_walks_round_a_low_prop_to_melee_range() {
    let (mut s, _) = barricade_room(NpcBehavior::ChaseHostile, NpcTuning::default());
    let mut hit = false;
    for _ in 0..(8.0 / DT) as usize {
        s.step(&idle(), DT);
        if s.player.health < 10_000.0 {
            hit = true;
            break;
        }
    }
    assert!(
        hit,
        "the hostile must get round the barricade, stuck in cell {} at ({:.2},{:.2})",
        s.npcs[0].pose.cell, s.npcs[0].pose.x, s.npcs[0].pose.y
    );
}

#[test]
fn a_ranged_hostile_closes_to_its_range_round_a_low_prop() {
    let tuning = NpcTuning {
        ranged_range: 1.2,
        ..NpcTuning::default()
    };
    let (mut s, cells) = barricade_room(NpcBehavior::Ranged, tuning);
    let mut close = false;
    for _ in 0..(10.0 / DT) as usize {
        s.step(&idle(), DT);
        let n = &s.npcs[0];
        let g = |c: u32, x: f32, y: f32| [(c % 3) as f32 + x, (c / 3) as f32 + y];
        let (a, p) = (g(n.pose.cell, n.pose.x, n.pose.y), g(cells[1], 0.5, 0.5));
        if (a[0] - p[0]).hypot(a[1] - p[1]) < 1.9 && n.pose.cell != cells[0] {
            close = true;
            break;
        }
    }
    assert!(
        close,
        "the marksman must walk round the barricade towards the player, stuck in cell {} at ({:.2},{:.2})",
        s.npcs[0].pose.cell, s.npcs[0].pose.x, s.npcs[0].pose.y
    );
}

/// Two one-cell rooms joined by a rotated (optionally mirrored) portal; the player stands behind
/// a barricade in the second room, in sight through the portal.
fn portal_world(flip: bool) -> GameSession {
    let mut b = WorldBuilder::new();
    let a = room(&mut b, 1, 1).at(0, 0);
    let qr = room(&mut b, 3, 3);
    let q = qr.at(1, 0);
    b.cell_mut(qr.at(1, 1)).prop = prop::BARRICADE;
    // a's east edge glued to q's south edge: a quarter turn.
    b.link_ex(a, 0, q, 3, EdgeKind::Open, flip, 0.0);
    let npc = npc_def(
        "brute",
        Pose::new(a, 0.4, 0.5, 0.0),
        NpcBehavior::ChaseHostile,
        NpcTuning::default(),
    );
    let world = b.finish(LevelMeta {
        spawn: Pose::new(qr.at(1, 2), 0.5, 0.5, 0.0),
        npcs: vec![npc],
        ..LevelMeta::default()
    });
    let mut s = session(world);
    s.player.health = 10_000.0;
    s
}

#[test]
fn a_hostile_follows_the_path_through_a_rotated_portal_round_a_prop() {
    for flip in [false, true] {
        let mut s = portal_world(flip);
        let mut hit = false;
        for _ in 0..(8.0 / DT) as usize {
            s.step(&idle(), DT);
            if s.player.health < 10_000.0 {
                hit = true;
                break;
            }
        }
        assert!(
            hit,
            "flip={flip}: stuck in cell {} at ({:.2},{:.2})",
            s.npcs[0].pose.cell, s.npcs[0].pose.x, s.npcs[0].pose.y
        );
    }
}


/// 3x3 room, a tall prop (blocks sight) in the middle cell, optionally also a void cell.
fn tall_prop_room(void: bool) -> GameSession {
    let mut b = WorldBuilder::new();
    let r = room(&mut b, 3, 3);
    b.cell_mut(r.at(1, 1)).prop = prop::SERVER_RACK;
    if void {
        b.cell_mut(r.at(1, 1)).flags |= manifold_core::consts::flag::VOID;
    }
    let npc = npc_def(
        "brute",
        Pose::new(r.at(0, 1), 0.5, 0.5, 0.0),
        NpcBehavior::ChaseHostile,
        NpcTuning::default(),
    );
    let world = b.finish(LevelMeta {
        spawn: Pose::new(r.at(2, 1), 0.5, 0.5, 0.0),
        npcs: vec![npc],
        ..LevelMeta::default()
    });
    let mut s = session(world);
    s.player.health = 10_000.0;
    s
}

#[test]
fn a_hunting_npc_without_sight_goes_round_a_blocking_or_void_cell() {
    for void in [false, true] {
        let mut s = tall_prop_room(void);
        let mut hit = false;
        for _ in 0..(10.0 / DT) as usize {
            s.step(&idle(), DT);
            if s.player.health < 10_000.0 {
                hit = true;
                break;
            }
        }
        assert!(
            hit && s.npcs[0].alive,
            "void={void}: alive={} stuck in cell {} at ({:.2},{:.2})",
            s.npcs[0].alive, s.npcs[0].pose.cell, s.npcs[0].pose.x, s.npcs[0].pose.y
        );
    }
}
