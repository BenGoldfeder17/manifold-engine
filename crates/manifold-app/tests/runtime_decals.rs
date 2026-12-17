//! A decal kind registered and a decal stamped while the game runs both reach the screen: the
//! headless shot path re-uploads the atlases and the placed decals when their revisions change.
//! Needs a hardware GPU; skips when there is none (a software adapter does not count).

use manifold_app::{AppOptions, run_scripted_shot};
use manifold_assets::{AtlasImage, DecalLook, load_rgba_256};
use manifold_core::LevelBlueprint;
use manifold_core::consts::WALL_T;
use manifold_core::view::PostProfile;
use manifold_gameplay::{DecalStamp, GameSession, PlayerInput, StandardGame};
use manifold_render::{DebugView, UpscaleMode, create_headless_context};

const LEVEL: &str = r#"
name = "late decal"
geometry_mode = "euclidean"
fog_density = 0.0
[spawn]
room = "r"
x = 0.5
y = 1.5
[[rooms]]
id = "r"
width = 3
depth = 3
"#;

#[test]
fn decals_registered_and_stamped_at_runtime_are_drawn() {
    let world = LevelBlueprint::from_toml_str(LEVEL).and_then(|b| b.compile()).expect("level");
    let session = GameSession::new(world, manifold_assets::AssetRegistry::builtin_starter(), PostProfile::CleanModern);
    let mut game = StandardGame::new("late decal", session);
    let mut opts = AppOptions { initial_size: (160, 90), ..AppOptions::default() };
    if let Err(e) = create_headless_context(opts.backend) {
        manifold_render::test_support::gpu_unavailable("GPU test", &e);
        return;
    }
    opts.render_config.upscale_mode = UpscaleMode::Bilinear;
    opts.render_config.debug_view = DebugView::Albedo;
    let dir = std::env::temp_dir().join(format!("manifold-runtime-decal-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let shot = dir.join("shot.png");

    run_scripted_shot(
        &mut game,
        &opts,
        3,
        |g, frame| {
            if frame == 1 {
                // A green decal kind that only exists from the second frame on, stamped on the
                // east wall straight ahead of the player (two cells east of the spawn cell).
                let mut img = AtlasImage::new(8, 8);
                img.fill_rect(0, 0, 8, 8, [20, 220, 40, 255]);
                let id = g.session.assets.add_decal("late_green", &img, DecalLook::default()).expect("add decal");
                let s = &mut g.session;
                let mut cell = s.player.pose.cell;
                for _ in 0..2 {
                    cell = s.world.cell(cell).edges[0].to;
                }
                let eye = s.player.camera(&s.world).pos[2];
                let stamp = DecalStamp { decal: id, size: 0.6, ..DecalStamp::default() };
                s.stamp_decal(cell, [1.0 - WALL_T, 0.5, eye], [-1.0, 0.0, 0.0], &stamp).expect("stamp on the wall");
            }
            PlayerInput::default()
        },
        &shot,
    )
    .expect("scripted shot");
    let rgba = load_rgba_256(&shot).expect("read shot");
    let _ = std::fs::remove_dir_all(&dir);
    let i = (128 * 256 + 128) * 4;
    let (r, g, b) = (rgba[i], rgba[i + 1], rgba[i + 2]);
    assert!(g > 150 && r < 90 && b < 90, "wall in front is {:?}, expected the green decal", (r, g, b));
}
