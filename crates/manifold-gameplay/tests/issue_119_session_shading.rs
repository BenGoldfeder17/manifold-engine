//! Issue 119: what the app told the session about drawing (`shading`) and what the game chose
//! (`physical_post_defaults`) survive every way a `LevelManager` makes a new session, and
//! `frame_post` gives a physical frame its post defaults.

use manifold_assets::AssetRegistry;
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::view::{AutoExposure, ExposureMode, PostEffectsState, PostProfile, ToneMapper};
use manifold_core::world::{LevelMeta, World};
use manifold_gameplay::{GameSession, LevelDescriptor, LevelManager};
use manifold_render::ShadingModel;

fn world(name: &str) -> World {
    let mut b = WorldBuilder::new();
    b.euclidean_room(3, 3, 0.0, 1.4, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, false, 0);
    b.finish(LevelMeta { name: name.into(), ..LevelMeta::default() })
}

#[test]
fn level_loads_and_respawns_keep_the_shading_model() {
    let levels = vec![
        LevelDescriptor::from_world("a", "A", world("a"), PostProfile::CleanModern),
        LevelDescriptor::from_world("b", "B", world("b"), PostProfile::CleanModern),
    ];
    let mut m =
        LevelManager::from_descriptors("issue 119", AssetRegistry::empty(), levels, Some("a"), false).expect("manager");
    assert_eq!(m.session().shading, ShadingModel::Stylised);
    m.session_mut().shading = ShadingModel::Physical;
    m.session_mut().physical_post_defaults = false;
    let check = |m: &LevelManager, what: &str| {
        assert_eq!(m.session().shading, ShadingModel::Physical, "{what}");
        assert!(!m.session().physical_post_defaults, "{what}");
    };

    m.load_level("b").expect("load b");
    assert_eq!(m.session().world.meta.name, "b");
    check(&m, "load_level");
    m.reload_current_level().expect("reload");
    check(&m, "reload_current_level");
    assert!(m.save_checkpoint());
    m.restore_checkpoint().expect("restore");
    check(&m, "restore_checkpoint");
    m.respawn().expect("respawn");
    check(&m, "respawn");
    m.load_prev_level().expect("previous");
    check(&m, "load_prev_level");
}

#[test]
fn frame_post_fills_in_physical_defaults_only_on_physical_frames() {
    let mut s = GameSession::new(world("post"), AssetRegistry::empty(), PostProfile::HighContrastSciFi);
    let own = PostEffectsState { profile: PostProfile::HighContrastSciFi, ..PostEffectsState::default() };
    assert_eq!(s.post, own);
    // Stylised: exactly the session's state.
    assert_eq!(s.frame_post(), own);
    // Physical: the unset exposure and look are filled in; the session's own state is not touched.
    s.shading = ShadingModel::Physical;
    let drawn = s.frame_post();
    assert_eq!(drawn, own.for_physical());
    assert_eq!(drawn.exposure_mode, ExposureMode::Auto(AutoExposure::day_night()));
    assert_eq!((drawn.tone_mapper, drawn.profile), (ToneMapper::Agx, PostProfile::HighContrastSciFi));
    assert_eq!(s.post, own);
    // What the game sets wins.
    s.post.exposure_mode = ExposureMode::Manual { ev100: 13.0 };
    s.post.vignette = 0.4;
    assert_eq!(s.frame_post(), s.post);
    // And the opt-out draws the state as it is.
    s.post = own;
    s.physical_post_defaults = false;
    assert_eq!(s.frame_post(), own);
}
