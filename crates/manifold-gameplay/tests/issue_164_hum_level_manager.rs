//! The luminaire hum switch (#164) under a `LevelManager`, as docs/AUDIO.md describes it: a
//! checkpoint saves the switch and a restore puts it back as it was when the checkpoint was taken,
//! and the level's entry checkpoint, taken as the level loads, holds the hum off.

use manifold_assets::AssetRegistry;
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::view::PostProfile;
use manifold_core::world::{LevelMeta, Pose, World};
use manifold_gameplay::{AmbientHum, LevelDescriptor, LevelManager};

fn room_world() -> World {
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(2, 1, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::CONCRETE, true, 0);
    b.finish(LevelMeta { spawn: Pose::new(r.at(0, 0), 0.5, 0.5, 0.0), ..LevelMeta::default() })
}

fn manager() -> LevelManager {
    let desc = LevelDescriptor::from_world("room", "Room", room_world(), PostProfile::CleanModern);
    LevelManager::from_descriptors("Hum", AssetRegistry::builtin_starter(), vec![desc], None, false).unwrap()
}

#[test]
fn a_respawn_to_the_entry_checkpoint_turns_the_hum_off_again() {
    let mut m = manager();
    assert_eq!(m.session().audio.ambient_hum, AmbientHum::Off, "a loaded level starts without the hum");
    // What a game does in `on_level_loaded`.
    m.session_mut().audio.ambient_hum = AmbientHum::Auto;
    assert!(m.respawn().unwrap());
    assert_eq!(m.session().audio.ambient_hum, AmbientHum::Off, "the entry checkpoint was taken before the game set it");
}

#[test]
fn a_saved_checkpoint_brings_back_the_switch_it_was_taken_with() {
    let mut m = manager();
    m.session_mut().audio.ambient_hum = AmbientHum::Level(0.03);
    assert!(m.save_checkpoint());
    m.session_mut().audio.ambient_hum = AmbientHum::Off;
    assert!(m.restore_checkpoint().unwrap());
    assert_eq!(m.session().audio.ambient_hum, AmbientHum::Level(0.03));

    m.session_mut().audio.ambient_hum = AmbientHum::Auto;
    assert!(m.respawn().unwrap(), "a respawn in the same level uses the saved checkpoint");
    assert_eq!(m.session().audio.ambient_hum, AmbientHum::Level(0.03));
}
