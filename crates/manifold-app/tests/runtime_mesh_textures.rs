//! A textured mesh added to the registry while the game runs is drawn with its texture: the
//! headless shot path re-uploads the mesh texture array when the registry's revision changes.
//! Needs a hardware GPU; skips when there is none (a software adapter does not count).

use manifold_app::{AppOptions, run_scripted_shot};
use manifold_assets::{CoordSpace, MeshAsset, MeshNode, PartBuilder, load_rgba_256};
use manifold_core::LevelBlueprint;
use manifold_core::view::PostProfile;
use manifold_gameplay::{GameSession, PlayerInput, StandardGame};
use manifold_render::{DebugView, UpscaleMode, create_headless_context};

const LEVEL: &str = r#"
name = "late texture"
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
[[actors]]
id = "late"
archetype = "static_prop"
room = "r"
x = 1.6
y = 1.5
scale = 1.0
mesh_asset = "late_box"
"#;

fn red_box() -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.set_texture(0);
    pb.add_box([-0.5, -0.5, 0.0], [0.5, 0.5, 1.0], [1.0; 4], 0.6, 0.0);
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    let red: Vec<u8> = (0..256 * 256).flat_map(|_| [220u8, 20, 20, 255]).collect();
    MeshAsset::finish_full(
        "late_box",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        vec![],
        vec![red],
        1.2,
    )
}

#[test]
fn mesh_textures_added_at_runtime_are_uploaded() {
    let world = LevelBlueprint::from_toml_str(LEVEL).and_then(|b| b.compile()).expect("level");
    let session = GameSession::new(world, manifold_assets::AssetRegistry::builtin_starter(), PostProfile::CleanModern);
    let mut game = StandardGame::new("late texture", session);
    let mut opts = AppOptions { initial_size: (160, 90), ..AppOptions::default() };
    if let Err(e) = create_headless_context(opts.backend) {
        manifold_render::test_support::gpu_unavailable("GPU test", &e);
        return;
    }
    opts.render_config.upscale_mode = UpscaleMode::Bilinear;
    opts.render_config.debug_view = DebugView::Albedo;
    let dir = std::env::temp_dir().join(format!("manifold-runtime-tex-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let shot = dir.join("shot.png");

    run_scripted_shot(
        &mut game,
        &opts,
        3,
        |g, frame| {
            if frame == 1 {
                // The mesh (and its texture layer) only exists from the second frame on.
                g.session.assets.add_mesh(red_box(), false).expect("add mesh");
            }
            PlayerInput::default()
        },
        &shot,
    )
    .expect("scripted shot");
    let rgba = load_rgba_256(&shot).expect("read shot");
    let _ = std::fs::remove_dir_all(&dir);
    // Centre of the view is the box: red texture, not the untextured white base colour.
    let i = (128 * 256 + 128) * 4;
    let (r, g, b) = (rgba[i], rgba[i + 1], rgba[i + 2]);
    assert!(r > 150 && g < 80 && b < 80, "box centre is {:?}, expected the red texture", (r, g, b));
}
