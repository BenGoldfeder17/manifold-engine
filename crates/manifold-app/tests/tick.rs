//! `tick_game` / `drive_scripted_frames`: hook order, input rewriting and level-change
//! notification, without a GPU.

use manifold_app::{drive_scripted_frames, tick_game};
use manifold_assets::{AssetRegistry, starter_euclidean_blueprint};
use manifold_core::view::PostProfile;
use manifold_gameplay::{GameEvent, GameSession, ManifoldGame, PlayerInput};

struct Recorder {
    session: GameSession,
    log: Vec<String>,
    generation: u64,
    ticks: u32,
    /// Replace the level from `on_tick` on this tick (1-based).
    load_level_on_tick: Option<u32>,
    /// Replace the level from `before_step` on this call (1-based).
    load_level_before_step: Option<u32>,
    before_calls: u32,
    seen_ability_1: bool,
}

impl Recorder {
    fn new() -> Self {
        let world = starter_euclidean_blueprint().compile().expect("starter level compiles");
        Self {
            session: GameSession::new(world, AssetRegistry::builtin_starter(), PostProfile::CleanModern),
            log: Vec::new(),
            generation: 1,
            ticks: 0,
            load_level_on_tick: None,
            load_level_before_step: None,
            before_calls: 0,
            seen_ability_1: false,
        }
    }
}

impl ManifoldGame for Recorder {
    fn title(&self) -> &str {
        "recorder"
    }
    fn session(&self) -> &GameSession {
        &self.session
    }
    fn session_mut(&mut self) -> &mut GameSession {
        &mut self.session
    }
    fn before_step(&mut self, input: &mut PlayerInput, _dt: f32) {
        self.before_calls += 1;
        self.log.push("before_step".into());
        self.seen_ability_1 |= input.abilities[0];
        // The game turns the player itself: the session must see this, not the app's input.
        input.look_yaw_delta = 0.5;
        input.look_pitch_delta = 0.0;
        if self.load_level_before_step == Some(self.before_calls) {
            self.generation += 1;
        }
    }
    fn on_tick(&mut self, _events: &[GameEvent], _dt: f32) {
        self.ticks += 1;
        self.log.push("on_tick".into());
        if self.load_level_on_tick == Some(self.ticks) {
            self.generation += 1;
        }
    }
    fn on_level_loaded(&mut self) {
        self.log.push("on_level_loaded".into());
    }
    fn world_generation(&self) -> u64 {
        self.generation
    }
}

#[test]
fn before_step_rewrites_the_input_the_session_sees() {
    let mut game = Recorder::new();
    let yaw0 = game.session.player.pose.yaw;
    let input = PlayerInput {
        look_yaw_delta: 0.0,
        ..PlayerInput::default()
    }
    .with_ability(0);
    assert!(!PlayerInput::default().with_ability(99).abilities.contains(&true), "slots past the last are ignored");
    tick_game(&mut game, input, 1.0 / 60.0);
    let turned = (game.session.player.pose.yaw - yaw0).abs();
    assert!((turned - 0.5).abs() < 1e-4, "player turned by {turned}, expected the 0.5 set in before_step");
    assert!(game.seen_ability_1, "before_step sees the ability press edges");
}

#[test]
fn hooks_run_in_order_and_level_loads_are_reported() {
    let mut game = Recorder::new();
    game.load_level_on_tick = Some(2);
    game.load_level_before_step = Some(3);
    for _ in 0..4 {
        tick_game(&mut game, PlayerInput::default(), 1.0 / 60.0);
    }
    assert_eq!(
        game.log,
        [
            "before_step",
            "on_tick",
            "before_step",
            "on_tick",
            "on_level_loaded", // level replaced in on_tick of frame 2
            "before_step",
            "on_tick",
            "on_level_loaded", // level replaced in before_step of frame 3
            "before_step",
            "on_tick",
        ]
    );
}

#[test]
fn scripted_frames_get_the_frame_index_and_see_level_switches() {
    let mut game = Recorder::new();
    game.load_level_on_tick = Some(3);
    let mut scripted = Vec::new();
    let mut changed = Vec::new();
    drive_scripted_frames(
        &mut game,
        5,
        |g, frame| {
            scripted.push(frame);
            // Stage the scene: the script can edit the session directly.
            g.session.hud.objective_text = format!("frame {frame}");
            PlayerInput {
                jump: frame == 0,
                ..PlayerInput::default()
            }
        },
        |g, frame, _out, level_changed| {
            assert_eq!(g.session.hud.objective_text, format!("frame {frame}"));
            changed.push(level_changed);
        },
    );
    assert_eq!(scripted, [0, 1, 2, 3, 4]);
    assert_eq!(changed, [false, false, true, false, false]);
    assert_eq!(game.ticks, 5);
}
