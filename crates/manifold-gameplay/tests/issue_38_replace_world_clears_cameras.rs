//! `GameSession::replace_world` clears the game cameras (their cells name the old world) and
//! turns the player body billboards back on, like every other session setting: a game sets them
//! again in `on_level_loaded`.

use manifold_assets::AssetRegistry;
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::view::PostProfile;
use manifold_core::world::{LevelMeta, Pose, World};
use manifold_gameplay::GameSession;

fn room_world(w: u32, d: u32) -> World {
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(w, d, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    b.finish(LevelMeta { spawn: Pose::new(r.at(0, 0), 0.5, 0.5, 0.0), ..LevelMeta::default() })
}

#[test]
fn replace_world_clears_camera_overrides_and_restores_body_sprites() {
    let mut s = GameSession::new(room_world(3, 3), AssetRegistry::builtin_starter(), PostProfile::CleanModern);
    let far = s.world.len() as u32 - 1;
    let mut cam = s.player.camera(&s.world);
    cam.cell = far;
    cam.pos = [0.5, 0.5, 0.6];
    s.set_camera_override(0, Some(cam));
    assert_eq!(s.camera_override(0).map(|c| c.cell), Some(far), "the override is set");
    s.player_body_sprites = false;

    // The new world still has the old camera's cell, so a kept override would still be used.
    s.replace_world(room_world(4, 4), PostProfile::CleanModern);
    assert!((far as usize) < s.world.len());
    assert_eq!(s.camera_override(0), None, "replace_world clears the game camera");
    assert!(s.camera_overrides.iter().all(Option::is_none), "{:?}", s.camera_overrides);
    assert_eq!(s.view_camera(0), s.player.camera(&s.world), "view 0 shows the player's eye again");
    assert_eq!(s.listener_pose(), s.player.pose, "and sound is heard from the player");
    assert!(s.player_body_sprites, "the body billboards are on again");
}
