//! `GameSession::replace_world`: a new world in the same session, with the asset registry moved
//! (not cloned), lighting baked for the new world, guests carried, queued audio requests carried
//! and the generation bumped.

use manifold_assets::{AssetRegistry, CoordSpace, MeshAsset, MeshNode, PartBuilder};
use manifold_audio::AudioEngine;
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::view::PostProfile;
use manifold_core::world::{LevelMeta, Pose, World};
use manifold_gameplay::{AudioEmitterDef, GameEvent, GameSession, ManifoldGame, PlayerInput, StandardGame};
use manifold_light::{BakeConfig, bake};

/// One room of `w` x `d` cells with a light, the player at its first cell.
fn room_world(w: u32, d: u32) -> World {
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(w, d, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    b.finish(LevelMeta { spawn: Pose::new(r.at(0, 0), 0.5, 0.5, 0.0), ..LevelMeta::default() })
}

/// A small box with one texture layer of its own.
fn textured_box(id: &str) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.set_texture(0);
    pb.add_box([-0.5, -0.5, 0.0], [0.5, 0.5, 1.0], [1.0; 4], 0.6, 0.0);
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    let green: Vec<u8> = (0..256 * 256).flat_map(|_| [20u8, 200, 40, 255]).collect();
    MeshAsset::finish_full(
        id,
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        vec![],
        vec![green],
        1.0,
    )
}

fn session(world: World) -> GameSession {
    GameSession::new(world, AssetRegistry::builtin_starter(), PostProfile::CleanModern)
}

#[test]
fn replace_world_moves_the_registry() {
    let mut s = session(room_world(3, 1));
    assert_eq!(s.world_generation(), 1, "a new session is generation 1");

    s.assets.add_mesh(textured_box("issue45_box"), false).expect("add mesh");
    let layer = s.assets.mesh("issue45_box").expect("mesh added").tex_base as usize;
    let extra = s.assets.add_texture_layer(vec![7u8; 256 * 256 * 4]).expect("add layer") as usize;
    let layer_ptr = s.assets.mesh_textures[layer].as_ptr();
    let extra_ptr = s.assets.mesh_textures[extra].as_ptr();
    let layers = s.assets.mesh_textures.len();
    let revision = s.assets.mesh_textures_revision();
    let meshes = s.assets.meshes().len();

    // Session settings that the swap resets to `GameSession::new`'s.
    s.max_thrown_orbs = 3;

    let other = room_world(4, 3);
    let expected_bake = bake(&other, &BakeConfig::default());
    let expected_cells = other.cells.clone();
    let spawn = other.meta.spawn;
    s.replace_world(other, PostProfile::CleanModern);

    // The registry was moved: same layers, same heap buffers, same revision.
    assert!(s.assets.mesh("issue45_box").is_some(), "the runtime mesh is still there");
    assert_eq!(s.assets.meshes().len(), meshes);
    assert_eq!(s.assets.mesh_textures.len(), layers);
    assert_eq!(s.assets.mesh_textures[layer].as_ptr(), layer_ptr, "the mesh's layer was moved, not cloned");
    assert_eq!(s.assets.mesh_textures[extra].as_ptr(), extra_ptr, "the extra layer was moved, not cloned");
    assert_eq!(s.assets.mesh_textures_revision(), revision);
    assert!(!s.assets.materials.is_empty(), "the session does not keep the empty placeholder");

    // The world is the new one, lit and packed for it.
    assert_eq!(s.world.len(), 12);
    assert_eq!(s.world.cells, expected_cells);
    assert_eq!(s.light_bake.lights.len(), 12);
    assert_eq!(s.light_bake, expected_bake, "lighting is baked for the new world");
    assert_eq!(s.gpu_cells.len(), 12);
    assert_eq!(s.player.pose.cell, spawn.cell, "a fresh player at the new spawn");
    assert_eq!(s.max_thrown_orbs, 8, "settings are those of GameSession::new");

    assert_eq!(s.world_generation(), 2);
    s.replace_world(room_world(2, 2), PostProfile::CleanModern);
    assert_eq!(s.world_generation(), 3);
    assert_eq!(s.world.len(), 4);
    assert_eq!(s.assets.mesh_textures[layer].as_ptr(), layer_ptr);
}

#[test]
fn guests_are_carried() {
    let mut s = session(room_world(3, 1));
    for i in 1..=2 {
        let spawn = s.default_guest_spawn(i);
        s.add_guest(spawn).expect("add guest");
    }
    assert_eq!(s.player_count(), 3);

    s.replace_world(room_world(4, 3), PostProfile::CleanModern);
    assert_eq!(s.world.len(), 12, "the world was replaced");
    assert_eq!(s.player_count(), 3, "both guests are carried into the new world");
    for i in 1..=2 {
        let want = s.default_guest_spawn(i);
        let got = s.guests[i - 1].pose;
        assert!((got.cell as usize) < s.world.len());
        assert_eq!((got.cell, got.x, got.y), (want.cell, want.x, want.y), "guest {i} stands next to the new spawn");
    }

    // A session without guests stays single-player.
    let mut solo = session(room_world(3, 1));
    solo.replace_world(room_world(2, 2), PostProfile::CleanModern);
    assert_eq!(solo.player_count(), 1);
}

/// A score over the built-in (synthesized) clips, so it works with `AudioEngine::silent()`.
const SCORE: &str = r#"
[parameters.mood]
[parameters.intensity]

[states.play]
track = "track_arcane_cathedral_choir"
[states.done]
track = "track_chase_tension_percussion"

[stingers.level_complete]
clip = "track_victory_horizon_theme"

[[bindings]]
event = "player_fired"
set_param = "intensity"
value = 0.9

[score]
initial_state = "play"
"#;

#[test]
fn queued_audio_is_carried_across_replace_world() {
    let mut game = StandardGame::new("t", session(room_world(3, 1)));
    let audio = AudioEngine::silent();
    audio.with_center(|ac| ac.load_score_toml(SCORE, "t").unwrap()).unwrap();
    game.sync_audio(&audio);

    // Requests of every kind queued in the frame that swaps the world.
    let out = game.session.step(&PlayerInput { fire: true, ..PlayerInput::default() }, 0.05);
    assert!(out.events.contains(&GameEvent::PlayerFired), "{:?}", out.events);
    let s = &mut game.session;
    s.set_music_state_now("done", 0.0);
    s.set_audio_param("mood", 0.25);
    s.fire_stinger("level_complete");
    s.play_sound_event("track_victory_horizon_theme", 0.5);
    let cell = s.player.pose.cell;
    let east = [s.player.pose.x + 0.3, s.player.pose.y, s.player.phys.z];
    assert!(s.play_sound_event_at(cell, east, "door_hydraulic_open", 0.8));
    assert!(s.play_sfx_at(cell, east, "door_hydraulic_open", 0.8));
    s.queued_sfx.push("ui_click_confirm".into());
    s.queued_music = Some("track_aether_ambient_synth".into());
    s.queued_ambience = Some("ambient_fluorescent_hum".into());
    s.add_audio_emitter(AudioEmitterDef {
        id: "radio".into(),
        cell,
        pos: east,
        sound: "ambient_reactor_drone".into(),
        ..AudioEmitterDef::default()
    });
    let commands = s.audio.commands.clone();
    let sfx = s.queued_sfx.clone();
    let positional = s.queued_positional_sfx.clone();
    let music = s.queued_music.clone();
    let ambience = s.queued_ambience.clone();
    assert_eq!(commands.len(), 5, "{commands:?}");
    assert_eq!(positional.len(), 1, "{positional:?}");

    s.replace_world(room_world(4, 3), PostProfile::CleanModern);
    assert_eq!(s.world.len(), 12, "the world was replaced");
    assert_eq!(s.audio.commands, commands);
    assert_eq!(s.queued_sfx, sfx);
    assert_eq!(s.queued_positional_sfx, positional);
    assert_eq!(s.queued_music, music);
    assert_eq!(s.queued_ambience, ambience);
    assert!(s.audio_emitters().is_empty(), "runtime emitters are session state of the old world");
    assert_eq!(s.audio_param("mood"), None, "the parameter mirror is the new session's");

    // As `on_level_loaded` would: a request made after the swap applies after the carried ones.
    s.set_audio_param("mood", 0.5);
    game.sync_audio(&audio);
    let st = audio.with_center(|ac| ac.inspect()).unwrap();
    assert_eq!(st.music_state.as_deref(), Some("done"));
    let param = |name: &str| audio.with_center(|ac| ac.param(name)).unwrap();
    assert!(param("mood").is_some_and(|v| (v - 0.5).abs() < 1e-6), "mood {:?}", param("mood"));
    assert!(
        param("intensity").is_some_and(|v| (v - 0.9).abs() < 1e-6),
        "the carried player_fired event reached the score's binding: {:?}",
        param("intensity")
    );
    let warnings = audio.with_center(|ac| ac.runtime_warnings().to_vec()).unwrap();
    assert!(warnings.is_empty(), "{warnings:?}");
}
