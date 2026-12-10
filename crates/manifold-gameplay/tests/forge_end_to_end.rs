//! End-to-end checks that cross crate boundaries: what the Asset Forge writes must be what the
//! Level Manager and the blueprint compiler read.

use manifold_assets::AssetRegistry;
use manifold_assets::bake_starter_content;
use manifold_assets::forge::{NpcCreateParams, create_level_asset, create_npc_asset};
use manifold_core::blueprint::LevelBlueprint;
use manifold_core::view::PostProfile;
use manifold_core::world::NpcBehavior;
use manifold_gameplay::{GameSession, LevelManager};
use std::path::PathBuf;

fn scratch_assets(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("manifold-e2e-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    bake_starter_content(&dir).expect("bake starter content");
    dir
}

#[test]
fn a_level_made_by_the_forge_is_loaded_by_the_level_manager() {
    let assets = scratch_assets("playlist");
    let before = LevelManager::load_from_dir(&assets)
        .expect("baked playlist loads")
        .levels()
        .len();

    create_level_asset(&assets, "neon_arena", "hybrid", "physics", false).expect("make level");
    // Making the same level again must update its entry, not add a second one.
    create_level_asset(&assets, "neon_arena", "hybrid", "physics", false).expect("make level again");

    let mut mgr = LevelManager::load_from_dir(&assets)
        .expect("the playlist written by the forge must parse in the Level Manager");
    assert_eq!(mgr.levels().len(), before + 1);
    assert!(mgr.levels().iter().any(|l| l.id == "neon_arena"));
    mgr.load_level("neon_arena")
        .expect("the forged level loads and compiles");
    assert_eq!(mgr.current_level().id, "neon_arena");
    assert!(!mgr.session().world.is_empty());

    let _ = std::fs::remove_dir_all(&assets);
}

#[test]
fn a_ranged_npc_template_made_by_the_forge_parses_with_the_ranged_behaviour() {
    let assets = scratch_assets("npc");
    let (path, _) = create_npc_asset(
        &assets,
        &NpcCreateParams {
            slug: "sentry_bot".into(),
            display_name: None,
            title: None,
            faction: None,
            role: "hostile".into(),
            behavior: "ranged".into(),
            mesh_asset: Some("npc_guard".into()),
            primary_color: "#803020".into(),
            accent_color: "gold".into(),
            greeting: None,
            force: false,
        },
    )
    .expect("make npc with the ranged behaviour");
    let src = std::fs::read_to_string(&path).unwrap();
    assert!(
        src.contains("behavior = \"ranged\""),
        "template should carry the ranged behaviour:\n{src}"
    );
    let _ = std::fs::remove_dir_all(&assets);
}

#[test]
fn npc_tuning_in_a_blueprint_reaches_the_live_npc() {
    let base = manifold_assets::starter_nexus_citadel_blueprint();
    let mut toml_src = base.to_toml_string().unwrap();
    // Append a tuning table to the last [[npcs]] entry and switch it to the ranged behaviour.
    let last_id = base.npcs.last().expect("the citadel has NPCs").id.clone();
    let mut bp = LevelBlueprint::from_toml_str(&toml_src).unwrap();
    let npc = bp.npcs.last_mut().unwrap();
    npc.behavior = NpcBehavior::Ranged;
    npc.tuning.ranged_range = 5.5;
    npc.tuning.projectile_damage = 21.0;
    npc.tuning.hover = 0.6;
    npc.tuning.hitbox_radius = Some(0.45);
    toml_src = bp.to_toml_string().unwrap();
    assert!(
        toml_src.contains("[npcs.tuning]"),
        "a non-default tuning is written as an [npcs.tuning] table"
    );

    let parsed = LevelBlueprint::from_toml_str(&toml_src).expect("tuning table parses");
    let world = parsed.compile().expect("compiles");
    let session = GameSession::new(world, AssetRegistry::builtin_starter(), PostProfile::CleanModern);
    let live = session
        .npcs
        .iter()
        .find(|n| n.id == last_id)
        .expect("the NPC is spawned");
    assert_eq!(live.behavior, NpcBehavior::Ranged);
    assert_eq!(live.ranged_range, 5.5);
    assert_eq!(live.projectile_damage, 21.0);
    assert_eq!(live.hover, 0.6);
    assert_eq!(live.hitbox_radius, 0.45);

    // A misspelled tuning key is an error, not silently ignored.
    let typo = toml_src.replace("ranged_range", "ranged_rnage");
    assert!(LevelBlueprint::from_toml_str(&typo).is_err());

    // Default tuning is not written at all, so existing blueprints serialise unchanged.
    assert!(!base.to_toml_string().unwrap().contains("tuning"));
}
