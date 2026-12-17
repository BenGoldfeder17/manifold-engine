//! Issue #121: a game can give the physical sky a horizon backdrop through its session
//! (`GameSession::set_backdrop`), which the app hands to the renderers.

use manifold_assets::AssetRegistry;
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::view::PostProfile;
use manifold_core::world::{Backdrop, LevelMeta, World};
use manifold_gameplay::GameSession;
use std::sync::Arc;

fn world() -> World {
    let mut b = WorldBuilder::new();
    b.euclidean_room(4, 4, 0.0, 8.0, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, true, 0);
    b.finish(LevelMeta::default())
}

fn hills(green: u8) -> Backdrop {
    Backdrop::new(4, 2, [30, green, 30, 255].repeat(8), -0.3, 0.1).unwrap().with_intensity(3000.0)
}

#[test]
fn a_session_holds_the_backdrop_it_was_given() {
    let mut s = GameSession::new(world(), AssetRegistry::empty(), PostProfile::CleanModern);
    assert!(s.backdrop().is_none(), "a new session has no backdrop");

    s.set_backdrop(Some(hills(200)));
    let first = Arc::clone(s.backdrop().expect("set"));
    assert_eq!(*first, hills(200));

    // The same picture again keeps the shared copy, so renderers see no change.
    s.set_backdrop(Some(hills(200)));
    assert!(Arc::ptr_eq(&first, s.backdrop().unwrap()));

    // Another picture replaces it.
    s.set_backdrop(Some(hills(90)));
    assert!(!Arc::ptr_eq(&first, s.backdrop().unwrap()));
    assert_eq!(**s.backdrop().unwrap(), hills(90));

    s.set_backdrop(None);
    assert!(s.backdrop().is_none());
}

#[test]
fn checkpoints_and_replace_world_keep_it_and_a_new_session_has_none() {
    let mut s = GameSession::new(world(), AssetRegistry::empty(), PostProfile::CleanModern);
    let saved = s.capture_state();
    s.set_backdrop(Some(hills(200)));
    let shared = Arc::clone(s.backdrop().unwrap());
    // `set_backdrop` and the `sky_backdrop` field are the same setting.
    assert!(Arc::ptr_eq(&shared, s.sky_backdrop.as_ref().expect("the field holds it")));

    // Restoring a checkpoint in place keeps the live backdrop (it is not part of the state).
    s.restore_state(&saved);
    assert!(Arc::ptr_eq(&shared, s.backdrop().expect("kept by restore_state")));

    // The backdrop is not part of the world: `replace_world` keeps the same shared copy, as it
    // keeps `sky_environment` (issue 105), so the renderers upload nothing.
    s.replace_world(world(), PostProfile::CleanModern);
    assert!(Arc::ptr_eq(&shared, s.backdrop().expect("kept by replace_world")));

    // A new session (a level load) starts without one, until the game sets it again.
    let fresh = GameSession::new(world(), AssetRegistry::empty(), PostProfile::CleanModern);
    assert!(fresh.backdrop().is_none());
}
