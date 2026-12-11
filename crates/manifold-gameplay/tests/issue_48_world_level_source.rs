//! `LevelSource::World` and `LevelSource::Generator`: a `LevelManager` hosts a world built in
//! Rust (respawn, reload, checkpoints, next level), and a world it cannot host is an error.

use manifold_assets::AssetRegistry;
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::validate::validate;
use manifold_core::view::{GameStatus, PostProfile};
use manifold_core::world::{CellId, EdgeKind, GeometryMode, LevelMeta, Plane, Pose, World};
use manifold_gameplay::{
    LevelDescriptor, LevelManager, LevelSource, ManagedGame, ManifoldGame, PlayerInput,
};
use std::sync::atomic::{AtomicUsize, Ordering};

const DT: f32 = 1.0 / 60.0;

fn host(levels: Vec<LevelDescriptor>) -> Result<LevelManager, String> {
    LevelManager::from_descriptors("issue 48", AssetRegistry::builtin_starter(), levels, None, false)
}

/// One solo frame like `manifold_app::tick_game`: step the session, then `on_tick`.
fn tick(game: &mut ManagedGame, dt: f32) {
    let out = game.session_mut().step(&PlayerInput::default(), dt);
    game.on_tick(&out.events, dt);
}

/// A 3x3 island (floor 0) beside a 3x3 pit (floor -8), open between them, with a kill plane at
/// z = -3. The player spawns in the island's middle. Returns the world and the pit's middle cell.
fn island_world() -> (World, CellId) {
    let mut b = WorldBuilder::new();
    let island = b.euclidean_room(3, 3, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    let pit = b.euclidean_room(3, 3, -8.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    b.seam(&island, 0, 0, &pit, 2, 0, 3, EdgeKind::Open, false, 0.0);
    let world = b.finish(LevelMeta {
        name: "Rust island".into(),
        spawn: Pose::new(island.at(1, 1), 0.5, 0.5, 0.0),
        kill_z: Some(-3.0),
        ..LevelMeta::default()
    });
    (world, pit.at(1, 1))
}

/// A room `2 + seed % 5` cells wide and 3 deep, in non-Euclidean mode (so a descriptor's mode is
/// seen to come from the world and not from `LevelMeta::default()`).
fn seeded_room(seed: u64) -> World {
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(2 + (seed % 5) as u32, 3, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::CONCRETE, false, 2);
    b.finish(LevelMeta {
        name: format!("room {seed}"),
        seed,
        geometry_mode: GeometryMode::NonEuclidean,
        spawn: Pose::new(r.at(0, 0), 0.5, 0.5, 0.0),
        ..LevelMeta::default()
    })
}

/// Calls of `counted_room`; only `generator_source_rebuilds_from_the_seed` uses it.
static COUNTED_BUILDS: AtomicUsize = AtomicUsize::new(0);

fn counted_room(seed: u64) -> World {
    COUNTED_BUILDS.fetch_add(1, Ordering::SeqCst);
    seeded_room(seed)
}

fn no_cells(_seed: u64) -> World {
    World::default()
}

#[test]
fn world_source_loads_and_respawns() {
    let (world, pit_cell) = island_world();
    let spawn = world.meta.spawn;
    let desc = LevelDescriptor::from_world(
        "island",
        "Rust Island",
        world.clone(),
        PostProfile::CinematicFilmic,
    );
    assert_eq!(desc.id, "island");
    assert_eq!(desc.title, "Rust Island");
    assert_eq!(desc.description, "Built in Rust");
    assert_eq!(desc.geometry_mode, world.meta.geometry_mode);
    assert_eq!(
        (&desc.music_track, &desc.ambience_track, &desc.next_level),
        (&None, &None, &None)
    );
    assert!(matches!(desc.source, LevelSource::World(_, PostProfile::CinematicFilmic)));

    // Hosted the way a game runs it: `ManagedGame`, ticked through the `ManifoldGame` trait.
    let mut game = ManagedGame::new(host(vec![desc]).expect("a world built in Rust loads"));
    assert_eq!(game.title(), "Rust Island");
    assert_eq!(game.session().world, world, "the session plays the world it was given");
    assert_eq!(game.session().post.profile, PostProfile::CinematicFilmic);
    let p = game.session().player.pose;
    assert_eq!((p.cell, p.x, p.y), (spawn.cell, spawn.x, spawn.y));
    let generation = game.world_generation();

    // Into the void: the player hangs over the pit, below the kill plane.
    {
        let s = game.session_mut();
        s.player.pose = Pose::new(pit_cell, 0.5, 0.5, 0.0);
        s.player.phys.z = -5.0;
    }
    tick(&mut game, DT);
    assert_eq!(game.session().status, GameStatus::GameOver, "below the kill plane is fatal");
    assert!(game.manager.respawn_pending().is_some(), "an automatic respawn is scheduled");

    // The Game Over screen stays up for `respawn_delay_secs`, then the player is back.
    let delay = game.manager.respawn_delay_secs;
    assert!(delay > 1.0, "default delay {delay}");
    let early = ((delay - 0.15) / 0.1) as usize;
    for _ in 0..early {
        tick(&mut game, 0.1);
    }
    assert_eq!(game.session().status, GameStatus::GameOver, "not before the delay");
    for _ in 0..10 {
        tick(&mut game, 0.1);
    }
    assert_eq!(game.session().status, GameStatus::Playing, "respawned");
    let p = game.session().player.pose;
    assert_eq!((p.cell, p.x, p.y), (spawn.cell, spawn.x, spawn.y), "back at the spawn");
    assert_eq!(game.manager.progress.respawns, 1);
    assert!(game.world_generation() > generation, "the app re-uploads the world");

    // A reload (F8) starts from a fresh copy of the world: a change made at runtime is gone.
    game.session_mut().world.cell_mut(spawn.cell).floor = Plane::flat(0.4);
    let generation = game.world_generation();
    game.manager.reload_current_level().expect("reload a World source");
    assert_eq!(game.session().world, world, "reloaded from the stored world");
    assert!(game.world_generation() > generation);
}

#[test]
fn generator_source_rebuilds_from_the_seed() {
    let desc = LevelDescriptor::generated(
        "maze",
        "Seeded Maze",
        counted_room,
        7,
        PostProfile::RetroCamcorder,
    );
    assert_eq!(COUNTED_BUILDS.load(Ordering::SeqCst), 1, "generated builds once, for the mode");
    assert_eq!(desc.title, "Seeded Maze");
    assert_eq!(desc.description, "Built in Rust");
    assert_eq!(desc.geometry_mode, GeometryMode::NonEuclidean, "the mode comes from the world");
    assert_eq!(
        (&desc.music_track, &desc.ambience_track, &desc.next_level),
        (&None, &None, &None)
    );
    assert!(matches!(
        desc.source,
        LevelSource::Generator { seed: 7, post_profile: PostProfile::RetroCamcorder, .. }
    ));

    let expected = seeded_room(7);
    assert_eq!(expected.len(), 12, "seed 7 gives a 4x3 room");
    let mut mgr = host(vec![desc]).expect("a generated level loads");
    assert_eq!(COUNTED_BUILDS.load(Ordering::SeqCst), 2, "the load built the level");
    assert_eq!(mgr.session().world, expected);
    assert_eq!(mgr.session().post.profile, PostProfile::RetroCamcorder);

    // Hot reload builds the level again from the same seed: a runtime change is gone.
    mgr.session_mut().world.cell_mut(5).floor = Plane::flat(0.4);
    let generation = mgr.world_generation();
    mgr.reload_current_level().expect("reload a Generator source");
    assert_eq!(COUNTED_BUILDS.load(Ordering::SeqCst), 3, "the reload built the level again");
    assert_eq!(mgr.session().world.len(), 12, "same cell count");
    assert_eq!(mgr.session().world, expected, "same world");
    assert!(mgr.world_generation() > generation);

    // Checkpoints: save, move on, restore.
    let saved = Pose::new(6, 0.25, 0.75, 1.0);
    mgr.session_mut().player.pose = saved;
    assert!(mgr.save_checkpoint(), "a checkpoint is taken while playing");
    mgr.session_mut().player.pose = Pose::new(11, 0.5, 0.5, 0.0);
    let generation = mgr.world_generation();
    assert_eq!(mgr.restore_checkpoint(), Ok(true));
    let p = mgr.session().player.pose;
    assert_eq!((p.cell, p.x, p.y), (saved.cell, saved.x, saved.y), "back at the checkpoint");
    assert_eq!(mgr.current_level().id, "maze");
    assert!(mgr.world_generation() > generation);
}

#[test]
fn invalid_world_is_an_error_not_a_panic() {
    // No cells: from a stored world and from a generator.
    let err = host(vec![LevelDescriptor::from_world(
        "empty",
        "Empty",
        World::default(),
        PostProfile::CleanModern,
    )])
    .err()
    .expect("an empty world is refused");
    assert!(err.contains("no cells"), "{err}");
    let err = host(vec![LevelDescriptor::generated(
        "empty_gen",
        "Empty",
        no_cells,
        3,
        PostProfile::CleanModern,
    )])
    .err()
    .expect("an empty generated world is refused");
    assert!(err.contains("no cells") && err.contains("seed 3"), "{err}");

    // A spawn cell outside the world.
    let mut lost = seeded_room(0);
    assert_eq!(lost.len(), 6);
    lost.meta.spawn.cell = 6;
    let err = host(vec![LevelDescriptor::from_world(
        "lost",
        "Lost spawn",
        lost.clone(),
        PostProfile::CleanModern,
    )])
    .err()
    .expect("a spawn outside the world is refused");
    assert!(err.contains("spawn cell 6") && err.contains("room 0"), "{err}");

    // The same level registered later: loading it fails and the current level stays.
    let mut mgr = host(vec![LevelDescriptor::from_world(
        "ok",
        "OK",
        seeded_room(1),
        PostProfile::CleanModern,
    )])
    .expect("a good world loads");
    mgr.register_level(LevelDescriptor::from_world(
        "lost",
        "Lost spawn",
        lost,
        PostProfile::CleanModern,
    ));
    let generation = mgr.world_generation();
    assert!(mgr.load_level("lost").is_err());
    assert_eq!(mgr.current_level().id, "ok");
    assert_eq!(mgr.session().world, seeded_room(1));
    assert_eq!(mgr.world_generation(), generation);

    // `validate` errors do not stop a load: a one-way link in a Euclidean-mode world.
    let mut b = WorldBuilder::new();
    let a = b.euclidean_room(2, 1, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::CONCRETE, false, 1);
    let c = b.euclidean_room(2, 1, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::CONCRETE, false, 1);
    b.link_one_way(a.at(1, 0), 0, c.at(0, 0), 2, EdgeKind::Open, false, 0.0);
    let one_way = b.finish(LevelMeta {
        geometry_mode: GeometryMode::Euclidean,
        spawn: Pose::new(a.at(0, 0), 0.5, 0.5, 0.0),
        ..LevelMeta::default()
    });
    let report = validate(&one_way);
    assert!(
        report.errors.iter().any(|e| e.contains("GeometryMode::Euclidean")),
        "the test world must fail validate: {:?}",
        report.errors
    );
    let mgr = host(vec![LevelDescriptor::from_world(
        "one_way",
        "One way",
        one_way.clone(),
        PostProfile::CleanModern,
    )])
    .expect("validate errors do not stop a load");
    assert_eq!(mgr.session().world, one_way);
    let reports = mgr.validate_all_levels();
    assert_eq!(reports.len(), 1);
    assert_eq!(reports[0].1.as_ref().expect("compiles").errors, report.errors);
}

#[test]
fn descriptor_is_clone() {
    let world = seeded_room(2);
    let desc = LevelDescriptor::from_world("w", "W", world.clone(), PostProfile::HighContrastSciFi);
    let d2 = desc.clone();
    let (w1, p1) = desc.source.compile().expect("compiles");
    let (w2, p2) = d2.source.compile().expect("the clone compiles");
    assert_eq!(w1, world);
    assert_eq!(w2, world);
    assert_eq!((p1, p2), (PostProfile::HighContrastSciFi, PostProfile::HighContrastSciFi));

    let gen_desc = LevelDescriptor::generated("g", "G", seeded_room, 4, PostProfile::CleanModern);
    let g2 = gen_desc.clone();
    let (g1w, _) = gen_desc.source.compile().expect("compiles");
    let (g2w, _) = g2.source.compile().expect("the clone compiles");
    assert_eq!(g1w, seeded_room(4));
    assert_eq!(g2w, g1w);

    // Both kinds in one playlist, with next-level loading from one to the other.
    let mut first = desc;
    first.next_level = Some("g".into());
    let mut mgr = host(vec![first, gen_desc]).expect("both load");
    assert_eq!(mgr.session().world, world);
    assert_eq!(mgr.load_next_level(), Ok(true));
    assert_eq!(mgr.current_level().id, "g");
    assert_eq!(mgr.session().world, seeded_room(4));
    assert_eq!(mgr.progress.completed_levels, vec!["w".to_string()]);
}
