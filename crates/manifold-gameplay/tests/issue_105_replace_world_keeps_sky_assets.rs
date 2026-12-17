//! Issue 105: the session's sky assets (`sky_backdrop`, `sky_environment`) are not part of the
//! world, so `GameSession::replace_world` keeps them, as it keeps the render state (`shading`,
//! `physical_post_defaults`).

use manifold_assets::AssetRegistry;
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::view::PostProfile;
use manifold_core::world::{Backdrop, LevelMeta, World};
use manifold_gameplay::GameSession;
use manifold_render::ShadingModel;
use std::sync::Arc;

fn world(name: &str) -> World {
    let mut b = WorldBuilder::new();
    b.euclidean_room(3, 3, 0.0, 1.4, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, false, 0);
    b.finish(LevelMeta { name: name.into(), ..LevelMeta::default() })
}

#[test]
fn replace_world_keeps_the_sky_assets_and_the_render_state() {
    let mut s = GameSession::new(world("a"), AssetRegistry::empty(), PostProfile::CleanModern);
    assert!(s.sky_backdrop.is_none() && s.sky_environment.is_none());
    let backdrop = Arc::new(Backdrop::new(2, 1, vec![255; 8], -0.1, 0.2).expect("backdrop"));
    s.sky_backdrop = Some(backdrop.clone());
    s.shading = ShadingModel::Physical;
    s.physical_post_defaults = false;

    s.replace_world(world("b"), PostProfile::CleanModern);
    assert_eq!(s.world.meta.name, "b");
    let kept = s.sky_backdrop.as_ref().expect("replace_world keeps the backdrop");
    assert!(Arc::ptr_eq(kept, &backdrop), "the same Arc, so the renderer uploads nothing");
    assert!(s.sky_environment.is_none());
    assert_eq!(s.shading, ShadingModel::Physical);
    assert!(!s.physical_post_defaults);

    // A new session starts without them.
    let fresh = GameSession::new(world("c"), AssetRegistry::empty(), PostProfile::CleanModern);
    assert!(fresh.sky_backdrop.is_none());
}
