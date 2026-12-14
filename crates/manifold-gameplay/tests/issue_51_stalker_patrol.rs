//! Each stalker AI state has its own movement target: `Chase` homes on the player, `Investigate`
//! walks to the cell where the player was last seen or heard (and goes for the player when it
//! finds them there), `Patrol` wanders from cell to cell without homing. `omniscient` restores
//! homing in every state (issue #51).

use manifold_assets::AssetRegistry;
use manifold_core::builder::{Patch, WorldBuilder};
use manifold_core::consts::{mat, prop};
use manifold_core::march::clear_line;
use manifold_core::rng::Rng;
use manifold_core::validate::walk_distances_to;
use manifold_core::view::{GameStatus, PostProfile};
use manifold_core::world::{ActorSpawnDef, CellId, EdgeKind, LevelMeta, Pose, StalkerTuning, World};
use manifold_gameplay::{AiBehaviorState, GameSession, PlayerInput};
use std::collections::BTreeSet;

const DT: f32 = 1.0 / 60.0;

fn open_room(b: &mut WorldBuilder, w: u32, h: u32) -> Patch {
    b.euclidean_room(w, h, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0)
}

/// A session on `world` with the player at `player` and a stalker `id` with `tuning` at
/// `stalker`. Returns the stalker's index.
fn session_with(
    mut world: World,
    player: Pose,
    id: &str,
    stalker: Pose,
    tuning: StalkerTuning,
) -> (GameSession, usize) {
    world.meta.spawn = player;
    let mut s = GameSession::new(world, AssetRegistry::builtin_starter(), PostProfile::CleanModern);
    let mut def = ActorSpawnDef::new(id, "stalker_ai", stalker);
    def.stalker = tuning;
    let i = s.spawn_actor_from_def(&def);
    (s, i)
}

fn step_still(s: &mut GameSession) {
    s.step(&PlayerInput::default(), DT);
}

fn frames(secs: f32) -> usize {
    (secs / DT).round() as usize
}

/// A 14x13 perfect maze (one path between any two cells; 182 cells), carved by a depth-first
/// walk from a fixed seed: every grid link that is not on the spanning tree becomes a wall.
/// (The seed is a layout choice: with some seeds the wanderer happens to walk into the player's
/// dead end within 60 s, which wandering may do.)
fn maze() -> (World, Patch) {
    let (w, h) = (14u32, 13u32);
    let mut b = WorldBuilder::new();
    let r = open_room(&mut b, w, h);
    let mut rng = Rng::new(1);
    let mut seen = vec![false; (w * h) as usize];
    // keep[c][e]: the link from cell index c across edge e is a passage.
    let mut keep = vec![[false; 4]; (w * h) as usize];
    let mut stack = vec![(0u32, 0u32)];
    seen[0] = true;
    while let Some(&(x, y)) = stack.last() {
        let mut next = Vec::new();
        for (e, dx, dy) in [(0u8, 1i32, 0i32), (1, 0, 1), (2, -1, 0), (3, 0, -1)] {
            let (nx, ny) = (x as i32 + dx, y as i32 + dy);
            if nx >= 0 && ny >= 0 && (nx as u32) < w && (ny as u32) < h && !seen[(ny as u32 * w + nx as u32) as usize] {
                next.push((e, nx as u32, ny as u32));
            }
        }
        if next.is_empty() {
            stack.pop();
            continue;
        }
        let (e, nx, ny) = next[rng.below(next.len())];
        keep[(y * w + x) as usize][e as usize] = true;
        keep[(ny * w + nx) as usize][((e + 2) % 4) as usize] = true;
        seen[(ny * w + nx) as usize] = true;
        stack.push((nx, ny));
    }
    for y in 0..h {
        for x in 0..w {
            for e in [0u8, 1] {
                let inside = if e == 0 { x + 1 < w } else { y + 1 < h };
                if inside && !keep[(y * w + x) as usize][e as usize] {
                    b.unlink(r.at(x, y), e);
                }
            }
        }
    }
    (b.finish(LevelMeta::default()), r)
}

fn walk_distance(s: &GameSession, from: CellId, to: CellId) -> u32 {
    walk_distances_to(&s.world, &[to])[from as usize]
}

/// The maze with a stalker in its south-west corner and the player standing still in the first
/// dead end (one passage, so out of sight from almost everywhere) 20 to 40 walk cells from it:
/// far enough to show homing, near enough for an omniscient stalker to arrive within 60 s.
fn maze_session(tuning: StalkerTuning) -> (GameSession, usize, CellId) {
    let (world, r) = maze();
    let start = r.at(0, 0);
    let from_start = walk_distances_to(&world, &[start]);
    let player_cell = r
        .cells()
        .find(|&c| {
            let passages = world.cell(c).edges.iter().filter(|e| e.kind == EdgeKind::Open).count();
            passages == 1 && (20..=40).contains(&from_start[c as usize])
        })
        .expect("the maze has a dead end 20 to 40 cells from the stalker");
    let player = Pose::new(player_cell, 0.5, 0.5, std::f32::consts::PI);
    let (s, i) = session_with(world, player, "stalker", Pose::new(start, 0.5, 0.5, 0.0), tuning);
    (s, i, player_cell)
}

#[test]
fn patrol_wanders_and_does_not_home() {
    let (mut s, i, player_cell) = maze_session(StalkerTuning::default());
    let initial = walk_distance(&s, s.actors[i].pose.cell, player_cell);
    assert!(initial >= 20, "the maze puts the stalker only {initial} walk cells from the player");

    let mut visited = BTreeSet::new();
    for frame in 0..frames(60.0) {
        step_still(&mut s);
        visited.insert(s.actors[i].pose.cell);
        assert_eq!(
            s.actors[i].ai_state,
            AiBehaviorState::Patrol,
            "a still, unseen player must not alert the stalker (frame {frame}, pose {:?})",
            s.actors[i].pose
        );
    }
    assert_eq!(s.status, GameStatus::Playing);
    let last = walk_distance(&s, s.actors[i].pose.cell, player_cell);
    assert!(visited.len() >= 6, "the stalker visited only {} cells in 60 s: {visited:?}", visited.len());
    assert!(
        2 * last >= initial,
        "the patrolling stalker homed in: {initial} walk cells from the player at the start, {last} after 60 s"
    );

    // The same setup with the old behaviour: it homes on the player and catches them.
    let omniscient = StalkerTuning { omniscient: true, ..StalkerTuning::default() };
    let (mut s, i, _) = maze_session(omniscient);
    for _ in 0..frames(60.0) {
        step_still(&mut s);
        if s.status != GameStatus::Playing {
            break;
        }
    }
    assert_eq!(
        s.status,
        GameStatus::GameOver,
        "an omniscient stalker must find the player within 60 s; last pose {:?}",
        s.actors[i].pose
    );
}

#[test]
fn investigate_in_the_players_cell_goes_for_the_player() {
    // The middle cell C of an open 3x3 room holds a server rack (full height, x 0.32..0.68,
    // y 0.28..0.72). The stalker stands north of it, the player south-east of it: the rack hides
    // the player. No stock prop leaves the straight walk free (every one that blocks the line
    // at 0.7 also stands on it), so the stalker has to slide along the rack's north face and
    // round its corner. A rack also makes C impossible to enter from its neighbours (`can_walk`),
    // so before this fix the stalker, finding no door with a finite distance, walked to the
    // middle of C and pressed against the rack's north face.
    let mut b = WorldBuilder::new();
    let r = open_room(&mut b, 3, 3);
    let c = r.at(1, 1);
    b.cell_mut(c).prop = prop::SERVER_RACK;
    b.cell_mut(c).prop_seed = 0;
    let world = b.finish(LevelMeta::default());
    let player = Pose::new(c, 0.85, 0.1, std::f32::consts::FRAC_PI_2);
    let stalker = Pose::new(c, 0.5, 0.95, 0.0);
    assert!(
        !clear_line(&world, c, [player.x, player.y, 0.7], [stalker.x, stalker.y, 0.7]),
        "the rack must hide the player from the stalker"
    );
    let (mut s, i) = session_with(world, player, "stalker", stalker, StalkerTuning::default());
    s.actors[i].ai_state = AiBehaviorState::Investigate;
    s.actors[i].ai_target_cell = Some(c);

    let dist = |s: &GameSession| {
        let a = s.actors[i].pose;
        (a.x - s.player.pose.x).hypot(a.y - s.player.pose.y)
    };
    let before = dist(&s);
    step_still(&mut s);
    assert_eq!(s.actors[i].ai_state, AiBehaviorState::Investigate, "the stalker must not see the player");
    let mut closest = dist(&s);
    for _ in 1..frames(1.5) {
        if s.status != GameStatus::Playing {
            break; // caught
        }
        step_still(&mut s);
        assert_ne!(s.actors[i].ai_state, AiBehaviorState::Patrol, "it gave up beside the player");
        closest = closest.min(dist(&s));
    }
    assert!(
        closest < 0.5 || s.status == GameStatus::GameOver,
        "the investigating stalker did not go for the player in its cell: {before:.3} at the start, \
         {closest:.3} at the closest; last pose {:?}",
        s.actors[i].pose
    );
}

#[test]
fn investigate_unreachable_target_gives_up() {
    // Corridor S - A - B; T is reached only through a vent from B. The player stands in a
    // separate room, out of sight and silent.
    let mut b = WorldBuilder::new();
    let r = open_room(&mut b, 3, 1);
    let t = open_room(&mut b, 1, 1).at(0, 0);
    b.link(r.at(2, 0), 0, t, 2, EdgeKind::Vent);
    let home = open_room(&mut b, 1, 1).at(0, 0);
    let world = b.finish(LevelMeta::default());
    let player = Pose::new(home, 0.5, 0.5, 0.0);
    let (mut s, i) =
        session_with(world, player, "stalker", Pose::new(r.at(0, 0), 0.5, 0.5, 0.0), StalkerTuning::default());
    // Sanity: T is reachable on foot only through the vent.
    assert!(walk_distance(&s, r.at(0, 0), t) < u32::MAX);
    s.actors[i].ai_state = AiBehaviorState::Investigate;
    s.actors[i].ai_target_cell = Some(t);
    step_still(&mut s);
    assert_eq!(
        s.actors[i].ai_state,
        AiBehaviorState::Patrol,
        "a target reachable only through a vent must be given up at once"
    );
    assert_eq!(s.actors[i].ai_target_cell, None);
}

#[test]
fn investigate_a_prop_cell_walks_into_it() {
    // Corridor S - A - T; T holds a server rack that `can_walk` refuses from A, yet a body can
    // enter T beside it. The player is in a separate room, out of sight and silent. The stalker
    // walks into T and only then returns to Patrol.
    let mut b = WorldBuilder::new();
    let r = open_room(&mut b, 3, 1);
    let (a, t) = (r.at(1, 0), r.at(2, 0));
    b.cell_mut(t).prop = prop::SERVER_RACK;
    b.cell_mut(t).prop_seed = 0;
    let home = open_room(&mut b, 1, 1).at(0, 0);
    let world = b.finish(LevelMeta::default());
    assert!(!manifold_core::validate::can_walk(&world, a, 0), "can_walk refuses A -> T");
    let player = Pose::new(home, 0.5, 0.5, 0.0);
    let (mut s, i) =
        session_with(world, player, "stalker", Pose::new(r.at(0, 0), 0.5, 0.5, 0.0), StalkerTuning::default());
    s.actors[i].ai_state = AiBehaviorState::Investigate;
    s.actors[i].ai_target_cell = Some(t);
    let mut reached = false;
    for _ in 0..(5.0 / DT) as usize {
        step_still(&mut s);
        if s.actors[i].ai_state != AiBehaviorState::Investigate {
            break;
        }
        reached |= s.actors[i].pose.cell == t;
    }
    assert!(
        reached || s.actors[i].pose.cell == t,
        "the stalker gave up on the prop cell before entering it; state {:?}, pose {:?}",
        s.actors[i].ai_state,
        s.actors[i].pose
    );
    assert_eq!(s.actors[i].ai_state, AiBehaviorState::Patrol, "it gives up once it is in T");
}

#[test]
fn stuck_patrol_repicks() {
    // Column S, C, N. A barricade spans C's middle from wall to wall; the stalker stands in C's
    // south half, so it can leave south but not north. The player is in a separate room.
    let mut b = WorldBuilder::new();
    let r = open_room(&mut b, 1, 3);
    let (sc, c, nc) = (r.at(0, 0), r.at(0, 1), r.at(0, 2));
    b.cell_mut(c).prop = prop::BARRICADE;
    b.cell_mut(c).prop_seed = 0;
    let home = open_room(&mut b, 1, 1).at(0, 0);
    let world = b.finish(LevelMeta::default());
    let player = Pose::new(home, 0.5, 0.5, 0.0);

    // Pick a stalker whose first patrol choice is the blocked north edge, so the test proves the
    // re-pick (the choice is a hash of the actor id; ids are tried in a fixed order).
    let (mut s, i) = (0..64)
        .find_map(|k| {
            let (mut s, i) = session_with(
                world.clone(),
                player,
                &format!("stalker{k}"),
                Pose::new(c, 0.5, 0.2, 0.0),
                StalkerTuning::default(),
            );
            step_still(&mut s);
            (s.actors[i].pose.y > 0.2 && s.actors[i].pose.cell == c).then_some((s, i))
        })
        .expect("no id among 64 picks the north edge first");

    let mut most_stuck = 0.0f32;
    let mut left = None;
    for frame in 0..frames(3.0) {
        step_still(&mut s);
        most_stuck = most_stuck.max(s.actors[i].stuck_secs);
        let cell = s.actors[i].pose.cell;
        if cell != c {
            left = Some((frame, cell));
            break;
        }
    }
    assert!(most_stuck > 0.5, "the stalker was never stuck against the barricade ({most_stuck:.2} s)");
    let (_, cell) =
        left.unwrap_or_else(|| panic!("the stalker did not leave C within 3 s; pose {:?}", s.actors[i].pose));
    assert_eq!(cell, sc, "it left through the south edge");
    assert_ne!(cell, nc);
}

#[test]
fn lost_sight_turns_chase_into_investigate_then_patrol() {
    // A 6x1 corridor: stalker in cell 0, player in cell 3 in sight. A separate closed room
    // to move the player into.
    let mut b = WorldBuilder::new();
    let r = open_room(&mut b, 6, 1);
    let away = open_room(&mut b, 1, 1).at(0, 0);
    let world = b.finish(LevelMeta::default());
    let seen_cell = r.at(3, 0);
    let player = Pose::new(seen_cell, 0.5, 0.5, std::f32::consts::PI);
    let (mut s, i) =
        session_with(world, player, "stalker", Pose::new(r.at(0, 0), 0.5, 0.5, 0.0), StalkerTuning::default());
    step_still(&mut s);
    assert_eq!(s.actors[i].ai_state, AiBehaviorState::Chase, "the stalker must see the player");
    assert_eq!(s.actors[i].ai_target_cell, Some(seen_cell));

    s.player.pose = Pose::new(away, 0.5, 0.5, 0.0);
    let lose = s.actors[i].stalker.lose_sight_secs;
    assert_eq!(lose, 4.0);
    // Just before `lose_sight_secs` it still chases.
    for _ in 0..frames(lose) - 3 {
        step_still(&mut s);
    }
    assert_eq!(s.actors[i].ai_state, AiBehaviorState::Chase, "it chased for less than lose_sight_secs");
    for _ in 0..6 {
        step_still(&mut s);
    }
    assert_eq!(s.actors[i].ai_state, AiBehaviorState::Investigate, "after lose_sight_secs it investigates");
    assert_eq!(s.actors[i].ai_target_cell, Some(seen_cell), "the target stays the last cell seen");

    let mut reached = false;
    for _ in 0..frames(6.0) {
        step_still(&mut s);
        reached |= s.actors[i].pose.cell == seen_cell;
        if s.actors[i].ai_state == AiBehaviorState::Patrol {
            break;
        }
    }
    assert!(reached, "it never reached the last seen cell; pose {:?}", s.actors[i].pose);
    assert_eq!(s.actors[i].ai_state, AiBehaviorState::Patrol, "at the empty last seen cell it patrols");
    assert_eq!(s.actors[i].ai_target_cell, None);
}

#[test]
fn patrol_consumes_no_rng() {
    let (mut s, i, _) = maze_session(StalkerTuning::default());
    let before = s.rng;
    for _ in 0..frames(10.0) {
        step_still(&mut s);
    }
    assert_eq!(s.actors[i].ai_state, AiBehaviorState::Patrol);
    assert!(s.actors[i].patrol_steps > 0, "the stalker did not patrol");
    assert_eq!(s.rng, before, "patrolling consumed random numbers");
}

#[test]
fn new_tuning_defaults_and_validation() {
    let t = StalkerTuning::default();
    assert_eq!(t.lose_sight_secs, 4.0);
    assert!(!t.omniscient);
    // A bad `lose_sight_secs` is reported like the other stalker numbers.
    let mut b = WorldBuilder::new();
    let c = open_room(&mut b, 1, 1).at(0, 0);
    let mut world = b.finish(LevelMeta::default());
    let mut def = ActorSpawnDef::new("hunter", "stalker_ai", Pose::new(c, 0.5, 0.5, 0.0));
    def.stalker.lose_sight_secs = -1.0;
    world.meta.actors.push(def);
    let warnings = manifold_core::validate::validate(&world).warnings;
    assert!(warnings.iter().any(|w| w.contains("'hunter'") && w.contains("lose_sight_secs")), "{warnings:?}");
}
