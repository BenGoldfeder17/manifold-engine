//! A body that stops NPCs (`RigidBody::blocks_npcs`) holds them at every frame length the
//! session accepts: a fast NPC on a 100 ms frame takes a step longer than its own radius, and
//! must not come out of the far side of a thin wall.

use manifold_assets::AssetRegistry;
use manifold_core::builder::{Patch, WorldBuilder};
use manifold_core::consts::mat;
use manifold_core::view::PostProfile;
use manifold_core::world::{LevelMeta, NpcBehavior, NpcDisposition, NpcRole, NpcSpawnDef, NpcTuning, Pose};
use manifold_gameplay::{BodyId, GameEvent, GameSession, PlayerInput};
use manifold_physics::{ColliderShape, RigidBody};

/// Corridor length in cells.
const W: u32 = 7;

fn chaser(pose: Pose, move_speed: f32, hitbox_radius: f32) -> NpcSpawnDef {
    NpcSpawnDef {
        id: "runner".into(),
        name: "Runner".into(),
        title: String::new(),
        faction: String::new(),
        role: NpcRole::Villager,
        disposition: NpcDisposition::Hostile,
        behavior: NpcBehavior::ChaseHostile,
        pose,
        scale: 1.0,
        mesh_asset: "npc_guard".into(),
        health: 300.0,
        move_speed,
        interact_radius: 1.85,
        sight_range: 12.0,
        waypoints: Vec::new(),
        greeting: String::new(),
        dialogue: Vec::new(),
        quest_id: None,
        quest_title: None,
        quest_objective: None,
        voice_sfx: None,
        portrait_color: [200, 200, 200],
        tuning: NpcTuning {
            chase_cells: 30,
            melee_damage: 5.0,
            hitbox_radius: Some(hitbox_radius),
            ..NpcTuning::default()
        },
    }
}

/// A 7x1 corridor: the player at its west end, a hostile chaser in column 5 and a wall across
/// column 3 (`2 * half` thick, centred on x 3.5) that stops NPCs.
fn corridor(move_speed: f32, hitbox_radius: f32, half: f32) -> (GameSession, Patch, BodyId) {
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(W, 1, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    let npcs = vec![chaser(Pose::new(r.at(5, 0), 0.5, 0.5, 3.1), move_speed, hitbox_radius)];
    let world = b.finish(LevelMeta { spawn: Pose::new(r.at(0, 0), 0.5, 0.5, 0.0), npcs, ..LevelMeta::default() });
    let mut s = GameSession::new(world, AssetRegistry::builtin_starter(), PostProfile::CleanModern);
    s.player.health = 10_000.0;
    s.player.max_health = 10_000.0;
    let shape = ColliderShape::Box { half_extents: [half, 0.5, 0.6] };
    let mut wall = RigidBody::static_hitbox(0, None, Pose::new(r.at(3, 0), 0.5, 0.5, 0.0), 0.0, shape);
    wall.blocks_npcs = true;
    let id = s.physics.add_body(wall);
    (s, r, id)
}

/// Absolute x of a pose in the corridor.
fn x_of(r: &Patch, p: Pose) -> f32 {
    (p.cell - r.at(0, 0)) as f32 + p.x
}

#[test]
fn a_fast_npc_does_not_tunnel_through_a_thin_wall_on_a_long_frame() {
    // (move speed, wall half thickness): the pairs a discrete test let through at dt 0.1.
    for (speed, half) in [
        (2.5f32, 0.05f32),
        (3.0, 0.05),
        (4.0, 0.05),
        (4.0, 0.15),
        (8.0, 0.05),
        (8.0, 0.005),
    ] {
        for dt in [0.1f32, 0.05, 1.0 / 30.0, 1.0 / 60.0] {
            let (mut s, r, wall) = corridor(speed, 0.2, half);
            let stop = 3.5 + half + s.npcs[0].hitbox_radius;
            let frames = (8.0 / dt) as usize;
            let mut reports = 0;
            for frame in 0..frames {
                let out = s.step(&PlayerInput::default(), dt);
                reports += out.events.iter().filter(|e| matches!(e, GameEvent::NpcBlocked { .. })).count();
                let x = x_of(&r, s.npcs[0].pose);
                assert!(
                    x >= stop - 2e-3,
                    "speed {speed}, wall half {half}, dt {dt}, frame {frame}: the NPC got into or past the wall (x {x})"
                );
            }
            let x = x_of(&r, s.npcs[0].pose);
            assert!((x - stop).abs() < 0.03, "speed {speed}, dt {dt}: it stands against the wall, x {x}");
            assert_eq!(s.npcs[0].blocked_by, Some(wall), "speed {speed}, wall half {half}, dt {dt}");
            assert!(reports >= 8, "it keeps reporting the wall: {reports} events (speed {speed}, dt {dt})");
            assert_eq!(s.player.health, 10_000.0, "the player behind the wall is not reached");
        }
    }
}

#[test]
fn a_small_fast_npc_is_held_too() {
    // A hitbox radius far below the length of one step.
    for dt in [0.1f32, 1.0 / 60.0] {
        let (mut s, r, wall) = corridor(6.0, 0.06, 0.02);
        let stop = 3.5 + 0.02 + s.npcs[0].hitbox_radius;
        for _ in 0..(6.0 / dt) as usize {
            s.step(&PlayerInput::default(), dt);
            let x = x_of(&r, s.npcs[0].pose);
            assert!(x >= stop - 2e-3, "dt {dt}: x {x}");
        }
        assert_eq!(s.npcs[0].blocked_by, Some(wall));
    }
}

#[test]
fn a_blocking_hitbox_that_changes_cell_still_stops_the_npcs_after_it() {
    // A slow NPC whose hitbox stops NPCs walks west across two cell borders with a fast chaser
    // pressed against its back. The bodies that stop NPCs are gathered once per step; the
    // chaser, stepped after it, must still find the hitbox in its new cell on the frame it
    // crosses.
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(W, 1, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    let mut front = chaser(Pose::new(r.at(4, 0), 0.5, 0.5, 3.1), 0.2, 0.2);
    front.id = "front".into();
    front.tuning.melee_damage = 0.0;
    let rear = chaser(Pose::new(r.at(6, 0), 0.5, 0.5, 3.1), 1.25, 0.2);
    let world = b.finish(LevelMeta {
        spawn: Pose::new(r.at(0, 0), 0.5, 0.5, 0.0),
        npcs: vec![front, rear],
        ..LevelMeta::default()
    });
    let mut s = GameSession::new(world, AssetRegistry::builtin_starter(), PostProfile::CleanModern);
    s.player.health = 10_000.0;
    let front_body = s.npcs[0].body_id.expect("the front NPC has a hitbox");
    assert!(s.physics.set_body_blocks_npcs(front_body, true));
    let reach = s.physics.body(front_body).unwrap().shape.radius_xy() + s.npcs[1].hitbox_radius;
    let (mut crossings, mut cell) = (0, s.npcs[0].pose.cell);
    for frame in 0..600 {
        s.step(&PlayerInput::default(), 1.0 / 60.0);
        let gap = x_of(&r, s.npcs[1].pose) - x_of(&r, s.npcs[0].pose);
        assert!(gap >= reach - 1e-3, "frame {frame}: the chaser got into the hitbox (gap {gap}, reach {reach})");
        if s.npcs[0].pose.cell != cell {
            cell = s.npcs[0].pose.cell;
            crossings += 1;
            assert_eq!(s.npcs[1].blocked_by, Some(front_body), "frame {frame}: blocked on the crossing frame too");
        }
    }
    assert_eq!(crossings, 2, "the front NPC crossed two cell borders");
}

#[test]
fn long_frames_change_nothing_without_a_blocking_body() {
    // The same fast NPC walks to the player when the wall does not ask to stop NPCs, and its
    // path is the one it takes with no wall at all.
    let run = |with_wall: bool| {
        let (mut s, r, wall) = corridor(4.0, 0.2, 0.05);
        if with_wall {
            assert!(s.physics.set_body_blocks_npcs(wall, false));
        } else {
            s.physics.remove_body(wall);
        }
        let mut xs = Vec::new();
        for _ in 0..40 {
            s.step(&PlayerInput::default(), 0.1);
            xs.push(x_of(&r, s.npcs[0].pose));
            assert_eq!(s.npcs[0].blocked_by, None);
        }
        xs
    };
    let plain = run(false);
    assert_eq!(run(true), plain);
    assert!(plain.last().is_some_and(|x| *x < 2.0), "it reached the player's side: {:?}", plain.last());
}
