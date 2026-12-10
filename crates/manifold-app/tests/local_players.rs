//! Local multiplayer in the app (issue 23): `tick_game_players` and the
//! `ManifoldGame::before_step_players` hook, `tick_game` as its one-player case, and the
//! headless split-screen shot (one renderer per view, each view showing its own player's
//! camera). The GPU test skips when there is no hardware GPU.

use manifold_app::{
    AppOptions, SplitDirection, ensure_local_players, run_scripted_shot_players, split_screen_rects,
    tick_game, tick_game_players,
};
use manifold_assets::{AssetRegistry, MeshGpuFrame, load_rgba_256};
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::view::{Camera, PostProfile, SpriteInst};
use manifold_core::world::{LevelMeta, Pose, World};
use manifold_gameplay::{GameSession, ManifoldGame, PlayerInput, StandardGame};
use manifold_render::{
    DebugView, FrameScene, RenderConfig, Renderer, UpscaleMode, create_headless_context,
};

const DT: f32 = 1.0 / 60.0;

/// A 6 x 2 room; player 0 spawns in the west end facing east.
fn world() -> World {
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(6, 2, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::CEIL_TILE, false, 0);
    b.finish(LevelMeta {
        spawn: Pose::new(r.at(0, 0), 0.5, 0.5, 0.0),
        ..LevelMeta::default()
    })
}

fn session() -> GameSession {
    GameSession::new(world(), AssetRegistry::builtin_starter(), PostProfile::CleanModern)
}

fn forward() -> PlayerInput {
    PlayerInput {
        move_forward: 1.0,
        ..PlayerInput::default()
    }
}

/// A game that only knows the single-player hook: it turns player 0 every frame.
struct OldGame {
    session: GameSession,
    before_calls: u32,
}

impl ManifoldGame for OldGame {
    fn title(&self) -> &str {
        "old"
    }
    fn session(&self) -> &GameSession {
        &self.session
    }
    fn session_mut(&mut self) -> &mut GameSession {
        &mut self.session
    }
    fn before_step(&mut self, input: &mut PlayerInput, _dt: f32) {
        self.before_calls += 1;
        input.look_yaw_delta = 0.25;
    }
}

/// A game using the multiplayer hook: it records how many inputs it saw and makes player 1
/// walk forward whatever the app sent.
struct NewGame {
    session: GameSession,
    seen: Vec<usize>,
}

impl ManifoldGame for NewGame {
    fn title(&self) -> &str {
        "new"
    }
    fn session(&self) -> &GameSession {
        &self.session
    }
    fn session_mut(&mut self) -> &mut GameSession {
        &mut self.session
    }
    fn before_step_players(&mut self, inputs: &mut [PlayerInput], _dt: f32) {
        self.seen.push(inputs.len());
        if let Some(p1) = inputs.get_mut(1) {
            *p1 = forward();
        }
    }
}

#[test]
fn the_default_hook_rewrites_player_0_only_and_guests_keep_their_own_input() {
    let mut game = OldGame { session: session(), before_calls: 0 };
    ensure_local_players(&mut game, 2);
    assert_eq!(game.session.player_count(), 2, "ensure_local_players adds the guest");
    let yaw0 = [game.session.player(0).pose.yaw, game.session.player(1).pose.yaw];
    let start1 = game.session.player(1).pose;
    for _ in 0..30 {
        tick_game_players(&mut game, &[PlayerInput::default(), forward()], DT);
    }
    assert_eq!(game.before_calls, 30, "before_step runs once per frame");
    let turned0 = game.session.player(0).pose.yaw - yaw0[0];
    assert!((turned0.abs() - 30.0 * 0.25).abs() < 1e-3, "player 0 turned by the hook ({turned0})");
    assert_eq!(game.session.player(1).pose.yaw, yaw0[1], "the hook does not touch player 1's input");
    let p1 = game.session.player(1).pose;
    assert!(p1 != start1, "player 1 walked with its own input");
    // Asking for fewer players than there are removes nobody.
    ensure_local_players(&mut game, 1);
    assert_eq!(game.session.player_count(), 2);
}

#[test]
fn the_multiplayer_hook_sees_one_input_per_player_and_can_rewrite_a_guests() {
    let mut game = NewGame { session: session(), seen: Vec::new() };
    tick_game(&mut game, PlayerInput::default(), DT);
    ensure_local_players(&mut game, 3);
    let start = game.session.player(1).pose;
    for _ in 0..30 {
        // The app sends input for player 0 only; the hook still gets an entry per player.
        tick_game_players(&mut game, &[PlayerInput::default()], DT);
    }
    assert_eq!(game.seen[0], 1, "one player before the guests joined");
    assert!(game.seen[1..].iter().all(|&n| n == 3), "{:?}", game.seen);
    assert!(game.session.player(1).pose != start, "the hook made player 1 walk");
}

/// A game that records every input its single-player hook is given.
struct RecordingGame {
    session: GameSession,
    seen: Vec<PlayerInput>,
}

impl ManifoldGame for RecordingGame {
    fn title(&self) -> &str {
        "recording"
    }
    fn session(&self) -> &GameSession {
        &self.session
    }
    fn session_mut(&mut self) -> &mut GameSession {
        &mut self.session
    }
    fn before_step(&mut self, input: &mut PlayerInput, _dt: f32) {
        self.seen.push(*input);
    }
}

#[test]
fn the_default_multiplayer_hook_hands_before_step_player_0s_input_only() {
    let mut game = RecordingGame { session: session(), seen: Vec::new() };
    ensure_local_players(&mut game, 3);
    let p0 = PlayerInput { move_forward: 0.25, look_yaw_delta: 0.01, ..PlayerInput::default() };
    let p1 = PlayerInput { move_forward: -0.5, jump: true, ..PlayerInput::default() };
    let p2 = PlayerInput { move_right: 0.75, fire: true, ..PlayerInput::default() };
    for _ in 0..4 {
        tick_game_players(&mut game, &[p0, p1, p2], DT);
    }
    assert_eq!(game.seen.len(), 4, "before_step runs once per frame, not once per player");
    assert!(game.seen.iter().all(|i| *i == p0), "it only ever sees player 0's input: {:?}", game.seen);
    // `tick_game` is the one-player case of the same path.
    tick_game(&mut game, p1, DT);
    assert_eq!(game.seen.last(), Some(&p1));
}

fn render_config(size: (u32, u32)) -> RenderConfig {
    RenderConfig {
        upscale_mode: UpscaleMode::Bilinear,
        debug_view: DebugView::Normal,
        output_size: size,
        ..RenderConfig::default()
    }
}

fn scene<'a>(
    world: &'a World,
    camera: Camera,
    meshes: &'a MeshGpuFrame,
    sprites: &'a [SpriteInst],
    view_player: u8,
) -> FrameScene<'a> {
    FrameScene {
        world: Some(world),
        camera,
        meshes: Some(meshes),
        sprites,
        fog_density: 0.0,
        reset_history: true,
        view_player,
        ..FrameScene::default()
    }
}

/// Mean absolute difference per channel between `half` (rows `y0..y0 + h` of the 256-wide
/// shot) and a 256 x `h` reference.
fn mean_diff(shot: &[u8], y0: usize, h: usize, reference: &[u8]) -> f32 {
    let mut sum = 0u64;
    for y in 0..h {
        for x in 0..256 {
            for c in 0..3 {
                let a = shot[((y0 + y) * 256 + x) * 4 + c];
                let b = reference[(y * 256 + x) * 4 + c];
                sum += a.abs_diff(b) as u64;
            }
        }
    }
    sum as f32 / (h * 256 * 3) as f32
}

#[test]
fn a_two_player_headless_shot_shows_each_players_camera_in_its_half() {
    if let Err(e) = create_headless_context(manifold_render::BackendPreference::Auto) {
        eprintln!("skipping GPU test: {e}");
        return;
    }
    let mut game = StandardGame::new("split", session());
    let mut opts = AppOptions {
        initial_size: (256, 256),
        local_players: 2,
        split: SplitDirection::Horizontal,
        ..AppOptions::default()
    };
    opts.render_config = render_config((256, 256));
    let dir = std::env::temp_dir().join(format!("manifold-split-screen-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("split.png");
    run_scripted_shot_players(
        &mut game,
        &opts,
        3,
        |g, frame| {
            if frame == 0 {
                // Player 1 stands in the east end, looking at the north wall up close;
                // player 0 looks down the whole room.
                let s = &mut g.session;
                let cell = s.player.pose.cell + 5;
                let z = s.world.cell(cell).floor.at(0.5, 0.3);
                let p1 = s.player_mut(1);
                p1.pose = Pose::new(cell, 0.5, 0.3, std::f32::consts::FRAC_PI_2);
                p1.phys.z = z;
            }
            vec![PlayerInput::default(), PlayerInput::default()]
        },
        &path,
    )
    .expect("split-screen shot");
    let shot = load_rgba_256(&path).expect("read the shot");
    let _ = std::fs::remove_dir_all(&dir);

    // Each player's camera rendered alone at its view's size, from the same session.
    let rects = split_screen_rects(2, (256, 256), SplitDirection::Horizontal);
    let ctx = create_headless_context(manifold_render::BackendPreference::Auto).unwrap();
    let s = &game.session;
    let reference = |view: usize| {
        let mut r = Renderer::new(
            &ctx.device,
            &ctx.queue,
            &ctx.info,
            wgpu::TextureFormat::Rgba8Unorm,
            render_config((rects[view].w, rects[view].h)),
        );
        r.upload_cells(&ctx.device, &ctx.queue, &s.gpu_cells);
        let (meshes, sprites) = s.build_visual_entities_for_view(view);
        let sc = scene(&s.world, s.view_camera(view), &meshes, &sprites, view as u8);
        r.render_to_rgba8(&ctx.device, &ctx.queue, &sc).0
    };
    let (ref0, ref1) = (reference(0), reference(1));
    let h = rects[0].h as usize;
    let top_own = mean_diff(&shot, 0, h, &ref0);
    let top_other = mean_diff(&shot, 0, h, &ref1);
    let bottom_own = mean_diff(&shot, h, h, &ref1);
    let bottom_other = mean_diff(&shot, h, h, &ref0);
    eprintln!("top: own {top_own:.2} other {top_other:.2}; bottom: own {bottom_own:.2} other {bottom_other:.2}");
    // Player 0's view also carries the session's built-in HUD text (a few percent of it).
    assert!(top_other > 20.0, "the two cameras must see different things ({top_other})");
    assert!(top_own < 4.0, "top half is player 0's camera (mean diff {top_own})");
    assert!(bottom_own < 4.0, "bottom half is player 1's camera (mean diff {bottom_own})");
    assert!(bottom_other > 20.0, "bottom half is not player 0's camera ({bottom_other})");
}
