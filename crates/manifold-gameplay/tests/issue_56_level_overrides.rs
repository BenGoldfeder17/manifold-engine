//! Material overrides and level loads: an override set on the current session's registry lasts
//! that session only; one set on `LevelManager::assets_mut()` reaches every later session.

use manifold_assets::{AssetRegistry, AtlasImage, MaterialOverride};
use manifold_core::blueprint::LevelBlueprint;
use manifold_core::world::GeometryMode;
use manifold_gameplay::{LevelDescriptor, LevelManager, LevelSource};

const ROOM: &str = r#"
name = "issue56"
geometry_mode = "euclidean"
[spawn]
room = "r"
x = 0.5
y = 0.5
[[rooms]]
id = "r"
width = 2
depth = 2
"#;

fn manager() -> LevelManager {
    let desc = LevelDescriptor {
        id: "room".into(),
        title: "room".into(),
        description: String::new(),
        geometry_mode: GeometryMode::Euclidean,
        music_track: None,
        ambience_track: None,
        next_level: None,
        source: LevelSource::InlineBlueprint(Box::new(LevelBlueprint::from_toml_str(ROOM).expect("blueprint"))),
    };
    LevelManager::from_descriptors("issue56", AssetRegistry::builtin_starter(), vec![desc], None, false)
        .expect("level compiles")
}

fn red() -> MaterialOverride {
    MaterialOverride::new(AtlasImage { width: 2, height: 2, rgba: [220, 20, 20, 255].repeat(4) })
}

#[test]
fn session_overrides_last_one_session_manager_overrides_every_session() {
    let mut mgr = manager();

    mgr.session_mut().assets.set_material_override(200, red()).unwrap();
    assert_ne!(mgr.session().assets.custom_pbr_slots[200], u32::MAX);
    mgr.reload_current_level().unwrap();
    assert_eq!(
        mgr.session().assets.custom_pbr_slots[200],
        u32::MAX,
        "an override on session.assets is gone after the level reloads"
    );

    mgr.assets_mut().set_material_override(201, red()).unwrap();
    assert_ne!(mgr.assets().custom_pbr_slots[201], u32::MAX);
    assert_eq!(mgr.session().assets.custom_pbr_slots[201], u32::MAX, "the current session has its own copy");
    mgr.reload_current_level().unwrap();
    let assets = &mgr.session().assets;
    assert_ne!(assets.custom_pbr_slots[201], u32::MAX, "an override on the manager reaches the reloaded session");
    assert_eq!(assets.custom_pbr_revision(), mgr.assets().custom_pbr_revision());
    mgr.reload_current_level().unwrap();
    assert_ne!(mgr.session().assets.custom_pbr_slots[201], u32::MAX, "and every session after it");
}
