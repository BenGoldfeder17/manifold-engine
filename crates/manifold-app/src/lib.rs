//! # Manifold App (`manifold-app`)
//!
//! Cross-platform native game runner built on `winit` + `wgpu` (Windows DX12/Vulkan, Linux Vulkan,
//! and Apple Silicon macOS Metal) with integrated:
//! - Remappable keyboard/mouse/gamepad input (`manifold-input`, `assets/config/controls.toml`, `gilrs`).
//! - Interactive Pause Menu, Level Select, Audio Center & Ray-Tracing Settings, Health/Ammo/Inventory
//!   HUD, and Dialogue overlay (`manifold-ui`).
//! - Dynamic colored portal-unfolded lighting, custom image PBR texture arrays, and `--headless-shot`.
//!
//! Every frame, in the window and headless alike, a game is advanced with [`tick_game_players`]
//! ([`tick_game`] is its one-player case): `before_step_players` (by default `before_step` for
//! player 0) -> `GameSession::step_players` -> `on_tick` -> `on_level_loaded` (when the level
//! changed). [`run_scripted_shot`] drives a game headlessly for a number of frames with
//! scripted input and saves the last frame as a PNG; [`run_scripted_shot_players`] does the
//! same for local split-screen multiplayer (`--players N`, [`split_screen_rects`]).

#![forbid(unsafe_code)]

mod export_audio;
pub use export_audio::{EXPORT_AUDIO_FRAMES, export_game_audio};

mod dynres;
pub use dynres::{DynamicResolution, DynamicResolutionController};

mod shot_timing;
pub use shot_timing::{HeadlessFrameTiming, ShotFrameTimings};

use manifold_assets::AtlasImage;
use manifold_audio::{AudioBus, AudioEngine};
use manifold_core::view::{GameStatus, MAX_PLAYERS, PostProfile};
use manifold_gameplay::{FrameStats, LevelManager, ManifoldGame, PlayerInput, PlayerView, SessionStepOut, ViewMode};
use manifold_input::{GamepadFrame, GamepadPoller, GamepadSnapshot, InputAction, InputMap, InputState};
use manifold_render::{
    BackendPreference, DebugView, FrameScene, QualityPreset, RenderConfig, Renderer, ShadingModel, UpscaleMode,
    create_headless_context,
};
use manifold_ui::{UiCommand, UiController, UiLevelItem, UiNav, UiRenderContext, UiSettingsSnapshot};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{DeviceEvent, DeviceId, ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Fullscreen, Window, WindowId};

/// Environment variable naming the assets folder (checked after [`AppOptions::assets_dir`]), or
/// an ordered path list of them (`;`-separated on Windows, `:` elsewhere; see
/// [`AppOptions::resolved_assets_dirs`]).
pub const ASSETS_DIR_ENV: &str = "MANIFOLD_ASSETS_DIR";

/// Fixed simulation step used by the headless runners.
pub const HEADLESS_DT: f32 = 1.0 / 60.0;

#[derive(Clone, Debug)]
pub struct AppOptions {
    /// Window size (`--size WxH`; default 1280x720), in logical pixels: the window is created
    /// at this size times the display's scale factor (1280x720 at 150 % scaling is 1920x1080
    /// physical pixels), and the renderer then takes its size from the window. A headless shot
    /// is this many pixels.
    pub initial_size: (u32, u32),
    pub backend: BackendPreference,
    pub render_config: RenderConfig,
    /// Optional headless screenshot path (`--headless-shot <file.png>`).
    pub headless_shot: Option<PathBuf>,
    /// Folder holding the game's assets (`config/controls.toml`, `audio/`, `music/`, ...).
    /// `None` means search for it; see [`find_assets_dir`]. The first `--assets`; more folders
    /// go in [`AppOptions::extra_assets_dirs`].
    pub assets_dir: Option<PathBuf>,
    /// `--` flags on the command line that the app does not know and the game did not declare
    /// (see [`AppOptions::from_args_with`]), in the order given. Each was reported on stderr and
    /// ignored. Empty by default.
    pub unknown_flags: Vec<String>,
    /// Assets folders searched after [`AppOptions::assets_dir`], in order (every `--assets`
    /// after the first). Earlier folders win: a game passes `--assets games/x/assets --assets
    /// assets` so its own sounds and controls replace the engine's and the engine's fill in the
    /// rest. See [`AppOptions::resolved_assets_dirs`]. Empty by default.
    pub extra_assets_dirs: Vec<PathBuf>,
    /// Open the window borderless fullscreen on the current monitor (`--fullscreen`;
    /// `--windowed` turns it off again). `F11` still toggles it at runtime, and the renderer
    /// takes its size from the window, so `initial_size` only matters in a window.
    pub fullscreen: bool,
    /// Local players sharing the window (`--players N`, 1 to [`MAX_PLAYERS`]; default 1).
    /// With more than one, the app adds the missing guests to the session (next to player 0,
    /// again after every level load), splits the window into one view per player
    /// ([`split_screen_rects`]) and gives player `i > 0` the gamepad in slot `i`.
    pub local_players: usize,
    /// How two players share the window (`--split horizontal|vertical`; default
    /// [`SplitDirection::Horizontal`], one view above the other). Three or four players always
    /// get quadrants.
    pub split: SplitDirection,
    /// `--third-person` / `--first-person` (the last one given wins): every unlocked local player
    /// starts in that view, fully out ([`apply_start_view`]; players whose
    /// [`manifold_gameplay::PlayerView::locked`] is set are skipped and named on stderr). `None`
    /// (default) leaves the game's choice.
    pub start_view: Option<ViewMode>,
    /// Dynamic resolution (`--target-fps N`, N > 0; default `None`, off): in a window, every
    /// 1.5 s of play the traced height ([`RenderConfig::max_render_height`]) is lowered by 15 %
    /// when the smoothed frame rate is more than 10 % below `N`, and raised by 10 % once it has
    /// met `N` for 4 s, between 360 px and the preset's height (or `--max-render-height`, when
    /// lower). A height that proved too slow is not tried again for 15 s (longer each time it
    /// fails again), so the height settles instead of hunting; [`AppOptions::dynamic_resolution`]
    /// holds every one of these numbers. It waits while a menu is open or the game is not
    /// playing, and does nothing where the cap cannot act ([`Renderer::render_cap_applies`]:
    /// debug views, `Bilinear`, DLSS). The window presents with vsync, so a target above the
    /// monitor's refresh rate is lowered to that rate (`--target-fps 144` on a 60 Hz display aims
    /// at 60); where the platform does not report the rate, the target is used as given. Each
    /// step resizes the render targets and restarts the temporal history. Headless shots ignore
    /// it, so they stay deterministic, unless [`AppOptions::headless_frame_timing`] says what
    /// frame time they should report.
    pub target_fps: Option<f32>,
    /// How dynamic resolution behaves when `target_fps` is set: its interval, thresholds, step
    /// sizes, floor and how long it avoids a height that was too slow. Set it in `main` before
    /// running the game; the default is tuned to change the height rarely.
    pub dynamic_resolution: DynamicResolution,
    /// Headless zero-GPU simulation (`--simulate <secs>`, secs > 0; default `None`): run the
    /// game loop and `build_visual_entities` for `<secs>` of simulated game time without opening
    /// a window or touching a GPU, print median/p90 tick & visual-build timings plus player state,
    /// and exit cleanly.
    pub simulate_secs: Option<f32>,
    /// Export the sounds the game registers from code and exit (`--export-audio <dir>`; default
    /// `None`): no window or GPU; [`export_game_audio`] runs [`EXPORT_AUDIO_FRAMES`] frames and
    /// writes them to `<dir>/registered_sounds/`, for `manifold audio list --dir <game assets>
    /// --dir <engine assets> --dir <dir>` and the other CLI audio tools (it prints that command
    /// with the game's assets search path).
    pub export_audio: Option<PathBuf>,
    /// Frames a `--headless-shot` simulates and renders before it saves the last one
    /// (`--shot-frames N`, 1..=4096; default [`DEFAULT_SHOT_FRAMES`] = 4). The temporal upscaler
    /// adds one jittered sample per frame, so a still of thin geometry (wires, railings, text)
    /// needs more frames than the default to settle: 16 to 32 with `--preset native`.
    pub shot_frames: u32,
    /// Supersampling of headless and scripted shots (`--shot-supersample N`, 1..=4; default 1 =
    /// off): the shot is rendered at `N` times `initial_size` in each direction (HUD included,
    /// which scales with the height) and box-filtered down in linear light to `initial_size`
    /// before it is saved. This is what anti-aliases geometry thinner than a traced pixel (wires,
    /// strings, stitching), which the temporal upscaler cannot: use it with `--preset native`. It
    /// costs `N * N` times the pixels, and `N` is lowered (with a note on stderr) where the
    /// larger picture would pass [`MAX_SHOT_SIDE`] pixels. The window is not affected.
    pub shot_supersample: u32,
    /// The frame time a headless shot reports to the game (`--headless-timing
    /// fixed|measured|<ms>`; default [`HeadlessFrameTiming::Fixed`]: 60 fps on every frame and
    /// `target_fps` unused, so shots are deterministic). With `Measured` or `Simulated`,
    /// `FrameStats` carries that frame time and `target_fps` steps the traced height as in a
    /// window (with [`AppOptions::dynamic_resolution`], on simulated time). The simulation itself
    /// always steps at [`HEADLESS_DT`].
    pub headless_frame_timing: HeadlessFrameTiming,
}

/// Frames a `--headless-shot` renders unless `--shot-frames` says otherwise.
pub const DEFAULT_SHOT_FRAMES: u32 = 4;
/// Largest `--shot-frames` value.
pub const MAX_SHOT_FRAMES: u32 = 4096;
/// Largest `--shot-supersample` factor.
pub const MAX_SHOT_SUPERSAMPLE: u32 = 4;
/// Longest side, in pixels, a supersampled shot is rendered at.
pub const MAX_SHOT_SIDE: u32 = 8192;

/// The supersampling factor a shot of `opts` uses: [`AppOptions::shot_supersample`] within
/// `1..=MAX_SHOT_SUPERSAMPLE`, lowered until the rendered picture's longer side fits
/// [`MAX_SHOT_SIDE`].
pub fn shot_supersample_factor(opts: &AppOptions) -> u32 {
    let longest = opts.initial_size.0.max(opts.initial_size.1).max(1);
    let mut n = opts.shot_supersample.clamp(1, MAX_SHOT_SUPERSAMPLE);
    while n > 1 && longest.saturating_mul(n) > MAX_SHOT_SIDE {
        n -= 1;
    }
    n
}

/// `opts` with its picture `factor` times as large in each direction (for a supersampled shot).
fn supersampled_options(opts: &AppOptions, factor: u32) -> AppOptions {
    let size = (opts.initial_size.0.max(1) * factor, opts.initial_size.1.max(1) * factor);
    let mut big = opts.clone();
    big.initial_size = size;
    big.render_config.output_size = size;
    big
}

/// Box-filters an RGBA8 picture down by `factor` in each direction, averaging colour in linear
/// light (alpha as stored). `width` and `height` are the size of `rgba` and must be multiples of
/// `factor`. Returns the smaller picture's `(width, height, rgba)`.
pub fn downsample_shot(width: u32, height: u32, rgba: &[u8], factor: u32) -> (u32, u32, Vec<u8>) {
    let n = factor.max(1);
    if n == 1 || rgba.len() != (width as usize) * (height as usize) * 4 {
        return (width, height, rgba.to_vec());
    }
    let to_linear: Vec<f32> = (0..256).map(|v| manifold_assets::math::srgb_to_linear(v as f32 / 255.0)).collect();
    let (w, h) = (width / n, height / n);
    let mut out = Vec::with_capacity((w * h * 4) as usize);
    let inv = 1.0 / (n * n) as f32;
    for y in 0..h {
        for x in 0..w {
            let mut sum = [0.0f32; 4];
            for sy in 0..n {
                for sx in 0..n {
                    let o = (((y * n + sy) * width + x * n + sx) * 4) as usize;
                    for c in 0..3 {
                        sum[c] += to_linear[rgba[o + c] as usize];
                    }
                    sum[3] += rgba[o + 3] as f32;
                }
            }
            for s in &sum[..3] {
                out.push((manifold_assets::math::linear_to_srgb(s * inv).clamp(0.0, 1.0) * 255.0).round() as u8);
            }
            out.push((sum[3] * inv).round() as u8);
        }
    }
    (w, h, out)
}

impl Default for AppOptions {
    fn default() -> Self {
        Self {
            initial_size: (1280, 720),
            backend: BackendPreference::Auto,
            render_config: RenderConfig::default(),
            headless_shot: None,
            assets_dir: None,
            unknown_flags: Vec::new(),
            extra_assets_dirs: Vec::new(),
            fullscreen: false,
            local_players: 1,
            split: SplitDirection::Horizontal,
            start_view: None,
            target_fps: None,
            dynamic_resolution: DynamicResolution::default(),
            simulate_secs: None,
            export_audio: None,
            shot_frames: DEFAULT_SHOT_FRAMES,
            shot_supersample: 1,
            headless_frame_timing: HeadlessFrameTiming::Fixed,
        }
    }
}

/// How the window is divided between two local players (see [`split_screen_rects`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SplitDirection {
    /// Player 0 on top, player 1 below (`--split horizontal`, the default).
    #[default]
    Horizontal,
    /// Player 0 on the left, player 1 on the right (`--split vertical`).
    Vertical,
}

/// One local player's rectangle of the window or headless image, in pixels from the top left.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ViewRect {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
}

impl ViewRect {
    /// `[x, y, w, h]`, as [`Renderer::render_frame_in_rect`] takes it.
    pub fn as_array(self) -> [u32; 4] {
        [self.x, self.y, self.w, self.h]
    }
}

/// The view rectangle of each of `players` local players (clamped to 1..=[`MAX_PLAYERS`]) in a
/// window of `size`: one player gets the whole window; two split it in half (`split`); three
/// and four get quadrants in reading order (with three, the bottom-right quadrant stays empty).
/// The rectangles never overlap and tile the window exactly (an odd pixel goes to the lower or
/// right view); in a window too small to split, every view is at least 1x1 and may overlap.
pub fn split_screen_rects(players: usize, size: (u32, u32), split: SplitDirection) -> Vec<ViewRect> {
    let (w, h) = (size.0.max(1), size.1.max(1));
    let (w0, h0) = (w / 2, h / 2);
    let r =
        |x: u32, y: u32, rw: u32, rh: u32| ViewRect { x: x.min(w - 1), y: y.min(h - 1), w: rw.max(1), h: rh.max(1) };
    match players.clamp(1, MAX_PLAYERS) {
        1 => vec![r(0, 0, w, h)],
        2 => match split {
            SplitDirection::Horizontal => vec![r(0, 0, w, h0), r(0, h0, w, h - h0)],
            SplitDirection::Vertical => vec![r(0, 0, w0, h), r(w0, 0, w - w0, h)],
        },
        n => [
            r(0, 0, w0, h0),
            r(w0, 0, w - w0, h0),
            r(0, h0, w0, h - h0),
            r(w0, h0, w - w0, h - h0),
        ][..n]
            .to_vec(),
    }
}

/// The next traced height for dynamic resolution ([`AppOptions::target_fps`]), from the
/// current one and `frame_secs`, the smoothed frame time (`1 / smoothed fps`; vsync keeps it at
/// or above the display's refresh period): more than 10 % over the target's frame time
/// (`frame_secs > 1.1 / target_fps`) gives 10 % less; at or under the target with a 5 % margin
/// (`frame_secs <= 1 / (0.95 * target_fps)`, so a game held at the target by vsync counts as
/// meeting it) gives 10 % more; in between, or with a frame time or target that is not a
/// positive number, the height is kept. A step always moves at least one pixel. The result
/// lies in `min_h..=max_h`, except that `max_h` wins when `min_h > max_h` (a view shorter than
/// the floor), and is never 0.
///
/// This is one memoryless step: called every half second it hunts around the height the game
/// can hold. The window no longer uses it; `--target-fps` runs a [`DynamicResolutionController`],
/// which a game stepping its own resolution should prefer too.
pub fn dynamic_render_height(current: u32, frame_secs: f32, target_fps: f32, min_h: u32, max_h: u32) -> u32 {
    let timing_ok = frame_secs.is_finite() && frame_secs > 0.0 && target_fps.is_finite() && target_fps > 0.0;
    let v = if !timing_ok {
        current
    } else if frame_secs > 1.1 / target_fps {
        ((current as f32 * 0.9).round() as u32).min(current.saturating_sub(1))
    } else if frame_secs <= 1.0 / (0.95 * target_fps) {
        ((current as f32 * 1.1).round() as u32).max(current.saturating_add(1))
    } else {
        current
    };
    // Not `clamp`: it panics when `min_h > max_h`.
    v.min(max_h).max(min_h.min(max_h)).max(1)
}

/// Refresh rate in Hz of the monitor `window` is on, when the platform reports it.
fn monitor_refresh_hz(window: &Window) -> Option<f32> {
    let mhz = window.current_monitor()?.refresh_rate_millihertz()?;
    Some(mhz as f32 / 1000.0)
}

/// `config` after [`ManifoldGame::adjust_render_config`] has run on a copy of it, with
/// `config`'s `output_size` kept (the window or view decides that, not the game). A model the
/// game switched by assigning `shading` takes its own sharpening default when the game left the
/// sharpness alone ([`RenderConfig::follow_shading_change`]).
fn game_render_config<G: ManifoldGame>(game: &mut G, config: RenderConfig, stats: &FrameStats) -> RenderConfig {
    let mut adjusted = config;
    game.adjust_render_config(&mut adjusted, stats);
    adjusted.output_size = config.output_size;
    adjusted.follow_shading_change(&config);
    adjusted
}

/// The settings menu's ray-quality label: the tier's `--quality` name (`Medium` included), or the
/// tier with "(custom)" when the game set its own mix of physical ray features.
fn ray_quality_label(config: &RenderConfig) -> String {
    match config.quality_name() {
        Some(name) => name[..1].to_ascii_uppercase() + &name[1..],
        None => format!("{:?} (custom)", config.quality),
    }
}

/// The flags [`AppOptions::from_args`] understands. Every other `--` flag is reported as unknown
/// unless the game declares it with [`AppOptions::from_args_with`]. A flag added to the parser
/// must be added here too (a value flag missing from this list is not warned about when its
/// value is missing).
pub const APP_FLAGS: &[&str] = &[
    "--fullscreen",
    "--windowed",
    "--headless-shot",
    "--assets",
    "--players",
    "--split",
    "--size",
    "--backend",
    "--quality",
    "--shading",
    "--preset",
    "--max-render-height",
    "--upscale",
    "--sharpness",
    "--shot-frames",
    "--shot-supersample",
    "--target-fps",
    "--third-person",
    "--first-person",
    "--simulate",
    "--export-audio",
    "--headless-timing",
];

/// Whether `flag` is one of [`APP_FLAGS`] (exactly; `--size=800x600` is not).
pub fn is_known_app_flag(flag: &str) -> bool {
    APP_FLAGS.contains(&flag)
}

/// Edit distance (insertions, deletions, substitutions) between two short strings.
fn levenshtein(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.chars().enumerate() {
        let mut cur = vec![i + 1; b.len() + 1];
        for (j, &cb) in b.iter().enumerate() {
            cur[j + 1] = (prev[j] + usize::from(ca != cb)).min(prev[j + 1] + 1).min(cur[j] + 1);
        }
        prev = cur;
    }
    prev[b.len()]
}

/// The ` (did you mean ...)` part of an unknown-flag warning: the app or game flag nearest to
/// `flag` (compared on the part before an `=`) within an edit distance of 2, or nothing.
fn unknown_flag_hint(flag: &str, game_flags: &[&str]) -> String {
    let (name, has_value) = match flag.split_once('=') {
        Some((name, _)) => (name, true),
        None => (flag, false),
    };
    let nearest = APP_FLAGS
        .iter()
        .chain(game_flags)
        .map(|known| (levenshtein(name, known), *known))
        .filter(|&(d, _)| d <= 2)
        .min_by_key(|&(d, _)| d);
    match nearest {
        Some((_, known))
            if has_value && matches!(known, "--fullscreen" | "--windowed" | "--third-person" | "--first-person") =>
        {
            format!(" (did you mean '{known}'? it takes no value)")
        }
        Some((_, known)) if has_value => {
            format!(" (did you mean '{known}'? put the value after a space, not '=')")
        }
        Some((_, known)) => format!(" (did you mean '{known}'?)"),
        None => String::new(),
    }
}

impl AppOptions {
    /// Parse `--headless-shot <path>`, `--size WxH` (logical pixels in a window, pixels
    /// headless), `--backend vulkan|dx12|metal`, `--quality`, `--shading stylised|physical`,
    /// `--preset native|quality|balanced|performance|ultra`, `--max-render-height N` (0 = no cap),
    /// `--target-fps N` (dynamic resolution, window only),
    /// `--assets <dir>` (repeatable: an ordered search path), `--players N`, `--split horizontal|vertical`,
    /// `--third-person` / `--first-person` ([`AppOptions::start_view`]; the last one given wins)
    /// and `--fullscreen` / `--windowed` (the last one given wins), and, listed in
    /// [`APP_FLAGS`] with the rest, `--upscale`, `--sharpness` (kept as given whichever side of
    /// `--shading` it is on), `--shot-frames`, `--shot-supersample`, `--simulate <secs>`,
    /// `--export-audio <dir>` and `--headless-timing fixed|measured|<ms>`, from
    /// `std::env::args()`. Values that cannot be parsed are reported on stderr and the default
    /// is kept. Any other `--` flag is reported on stderr (with the nearest known flag when it
    /// looks like a typo), listed in [`AppOptions::unknown_flags`] and ignored; a game that reads
    /// flags of its own from the same command line declares them with
    /// [`AppOptions::from_env_args_with`]. A bare `--` ends parsing: nothing after it is read.
    pub fn from_env_args() -> Self {
        Self::from_env_args_with(&[])
    }

    /// [`AppOptions::from_env_args`] for a game that reads its own flags from the same command
    /// line: `game_flags` (e.g. `&["--demo-shot", "--at"]`) are not reported as unknown, and a
    /// value after one (a token not starting with `--`) is skipped too.
    pub fn from_env_args_with(game_flags: &[&str]) -> Self {
        let args: Vec<String> = std::env::args().skip(1).collect();
        Self::from_args_with(&args, game_flags)
    }

    /// Same as [`AppOptions::from_env_args`] for an explicit argument list.
    pub fn from_args(args: &[String]) -> Self {
        Self::from_args_with(args, &[])
    }

    /// Same as [`AppOptions::from_env_args_with`] for an explicit argument list.
    pub fn from_args_with(args: &[String], game_flags: &[&str]) -> Self {
        let mut opts = Self::default();
        // `--sharpness` is applied after the loop so it wins over `--shading`, which rewrites a
        // sharpness that equals either model's default, wherever the two flags stand.
        let mut sharpness: Option<f32> = None;
        let mut i = 0;
        while i < args.len() {
            let value = args.get(i + 1);
            match (args[i].as_str(), value) {
                ("--fullscreen", _) => opts.fullscreen = true,
                ("--windowed", _) => opts.fullscreen = false,
                ("--third-person", _) => opts.start_view = Some(ViewMode::ThirdPerson),
                ("--first-person", _) => opts.start_view = Some(ViewMode::FirstPerson),
                ("--headless-shot", Some(v)) => {
                    opts.headless_shot = Some(PathBuf::from(v));
                    i += 1;
                }
                ("--assets", Some(v)) => {
                    // The first `--assets` is the main folder; each further one is searched
                    // after it, in order.
                    if opts.assets_dir.is_none() {
                        opts.assets_dir = Some(PathBuf::from(v));
                    } else {
                        opts.extra_assets_dirs.push(PathBuf::from(v));
                    }
                    i += 1;
                }
                ("--players", Some(v)) => {
                    match v.parse::<usize>() {
                        Ok(n) if (1..=MAX_PLAYERS).contains(&n) => opts.local_players = n,
                        _ => eprintln!("manifold-app: ignoring --players '{v}' (expected 1 to {MAX_PLAYERS})"),
                    }
                    i += 1;
                }
                ("--split", Some(v)) => {
                    match v.to_ascii_lowercase().as_str() {
                        "horizontal" | "h" | "top-bottom" => opts.split = SplitDirection::Horizontal,
                        "vertical" | "v" | "side-by-side" => opts.split = SplitDirection::Vertical,
                        _ => eprintln!("manifold-app: ignoring --split '{v}' (expected horizontal or vertical)"),
                    }
                    i += 1;
                }
                ("--size", Some(v)) => {
                    match parse_wh(v) {
                        Some((w, h)) => {
                            opts.initial_size = (w, h);
                            opts.render_config.output_size = (w, h);
                        }
                        None => eprintln!("manifold-app: ignoring --size '{v}' (expected WIDTHxHEIGHT)"),
                    }
                    i += 1;
                }
                ("--backend", Some(v)) => {
                    opts.backend = match v.to_ascii_lowercase().as_str() {
                        "vulkan" | "vk" => BackendPreference::Vulkan,
                        "dx12" | "d3d12" => BackendPreference::Dx12,
                        "metal" | "mtl" => BackendPreference::Metal,
                        "auto" => BackendPreference::Auto,
                        other => {
                            eprintln!("manifold-app: unknown --backend '{other}', using auto");
                            BackendPreference::Auto
                        }
                    };
                    i += 1;
                }
                ("--quality", Some(v)) => {
                    if !opts.render_config.set_quality_name(v) {
                        eprintln!(
                            "manifold-app: unknown --quality '{}', using high (expected off, low, medium, high or ultra)",
                            v.to_ascii_lowercase()
                        );
                        opts.render_config.set_quality_name("high");
                    }
                    i += 1;
                }
                ("--shading", Some(v)) => {
                    match ShadingModel::from_name(v) {
                        Some(m) => opts.render_config.set_shading(m),
                        None => eprintln!("manifold-app: ignoring --shading '{v}' (expected stylised or physical)"),
                    }
                    i += 1;
                }
                ("--preset", Some(v)) => {
                    match QualityPreset::from_name(v) {
                        Some(p) => opts.render_config.quality_preset = p,
                        None => eprintln!(
                            "manifold-app: ignoring --preset '{v}' (expected native, quality, balanced, performance or ultra)"
                        ),
                    }
                    i += 1;
                }
                ("--max-render-height", Some(v)) => {
                    match v.parse::<u32>() {
                        Ok(h) => opts.render_config.max_render_height = h,
                        Err(_) => eprintln!(
                            "manifold-app: ignoring --max-render-height '{v}' (expected a height in pixels, 0 for no cap)"
                        ),
                    }
                    i += 1;
                }
                ("--upscale", Some(v)) => {
                    match v.to_ascii_lowercase().as_str() {
                        "auto" => opts.render_config.upscale_mode = UpscaleMode::Auto,
                        "dlss" => opts.render_config.upscale_mode = UpscaleMode::Dlss,
                        "tsr" | "fsr" | "tsr_rcas" => opts.render_config.upscale_mode = UpscaleMode::TsrRcas,
                        "bilinear" | "none" => opts.render_config.upscale_mode = UpscaleMode::Bilinear,
                        _ => eprintln!("manifold-app: ignoring --upscale '{v}' (expected auto, dlss, tsr or bilinear)"),
                    }
                    i += 1;
                }
                ("--sharpness", Some(v)) => {
                    match v.parse::<f32>() {
                        Ok(s) if s.is_finite() && (0.0..=1.0).contains(&s) => sharpness = Some(s),
                        _ => eprintln!("manifold-app: ignoring --sharpness '{v}' (expected a number from 0 to 1)"),
                    }
                    i += 1;
                }
                ("--shot-frames", Some(v)) => {
                    match v.parse::<u32>() {
                        Ok(n) if (1..=MAX_SHOT_FRAMES).contains(&n) => opts.shot_frames = n,
                        _ => eprintln!(
                            "manifold-app: ignoring --shot-frames '{v}' (expected a whole number from 1 to {MAX_SHOT_FRAMES})"
                        ),
                    }
                    i += 1;
                }
                ("--shot-supersample", Some(v)) => {
                    match v.parse::<u32>() {
                        Ok(n) if (1..=MAX_SHOT_SUPERSAMPLE).contains(&n) => opts.shot_supersample = n,
                        _ => eprintln!(
                            "manifold-app: ignoring --shot-supersample '{v}' (expected a whole number from 1 to {MAX_SHOT_SUPERSAMPLE})"
                        ),
                    }
                    i += 1;
                }
                ("--target-fps", Some(v)) => {
                    match v.parse::<f32>() {
                        Ok(fps) if fps.is_finite() && fps > 0.0 => opts.target_fps = Some(fps),
                        _ => eprintln!("manifold-app: ignoring --target-fps '{v}' (expected a frame rate above 0)"),
                    }
                    i += 1;
                }
                ("--simulate", Some(v)) => {
                    match v.parse::<f32>() {
                        Ok(secs) if secs.is_finite() && secs > 0.0 => opts.simulate_secs = Some(secs),
                        _ => eprintln!("manifold-app: ignoring --simulate '{v}' (expected seconds above 0)"),
                    }
                    i += 1;
                }
                ("--export-audio", Some(v)) => {
                    opts.export_audio = Some(PathBuf::from(v));
                    i += 1;
                }
                ("--headless-timing", Some(v)) => {
                    match HeadlessFrameTiming::from_name(v) {
                        Some(mode) => opts.headless_frame_timing = mode,
                        None => eprintln!(
                            "manifold-app: ignoring --headless-timing '{v}' (expected fixed, measured, or a frame time in milliseconds above 0)"
                        ),
                    }
                    i += 1;
                }
                ("--", _) => break,
                (flag, None) if is_known_app_flag(flag) => {
                    eprintln!("manifold-app: {flag} needs a value; it is ignored");
                }
                (flag, value) if game_flags.contains(&flag) => {
                    if value.is_some_and(|v| !v.starts_with("--")) {
                        i += 1;
                    }
                }
                (flag, _) if flag.starts_with("--") => {
                    let hint = unknown_flag_hint(flag, game_flags);
                    eprintln!(
                        "manifold-app: unknown flag '{flag}'{hint}; it is ignored (games declare their own flags with AppOptions::from_args_with)"
                    );
                    opts.unknown_flags.push(flag.to_string());
                }
                _ => {}
            }
            i += 1;
        }
        if let Some(s) = sharpness {
            opts.render_config.rcas_sharpness = s;
        }
        opts
    }

    /// The assets folder to use: [`AppOptions::assets_dir`], then `$MANIFOLD_ASSETS_DIR` (the
    /// first existing entry when it is a path list), then `./assets`, then an `assets` folder beside the
    /// executable or in one of its parent folders. Says on stderr which one was picked when it
    /// came from the environment variable or the executable's location, and when none was found
    /// (the game then runs on built-in content). A game that loads its own content should
    /// resolve once and store the result in [`AppOptions::assets_dir`] so the app uses the same
    /// folder. This is the first folder of [`AppOptions::resolved_assets_dirs`].
    pub fn resolved_assets_dir(&self) -> Option<PathBuf> {
        let dir = self.first_assets_dir();
        if dir.is_none() {
            if let Some(explicit) = &self.assets_dir {
                eprintln!("manifold-app: --assets folder '{}' does not exist", explicit.display());
            }
            report_no_assets_dir();
        }
        dir
    }

    /// [`AppOptions::resolved_assets_dir`] without the messages for a folder that is not found.
    fn first_assets_dir(&self) -> Option<PathBuf> {
        let env = std::env::var_os(ASSETS_DIR_ENV)
            .and_then(|list| std::env::split_paths(&list).find(|d| !d.as_os_str().is_empty() && d.is_dir()));
        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        let exe = std::env::current_exe().ok();
        match find_assets_dir(self.assets_dir.as_deref(), env.as_deref(), &cwd, exe.as_deref()) {
            Some((dir, AssetsDirSource::WorkingDir | AssetsDirSource::Explicit)) => Some(dir),
            Some((dir, source)) => {
                eprintln!("manifold-app: using assets from {} ({})", dir.display(), source.describe());
                Some(dir)
            }
            None => None,
        }
    }

    /// The ordered assets search path the app loads audio and `config/controls.toml` from
    /// (earlier folders win): [`AppOptions::resolved_assets_dir`] first, then each
    /// [`AppOptions::extra_assets_dirs`] entry that is a folder (stderr says which are not),
    /// then the entries of a `MANIFOLD_ASSETS_DIR` path list not used yet. A folder named twice
    /// (compared by its canonical path) is listed once, as first spelled. Meshes, textures and
    /// levels are still loaded from the first folder only. When the first folder is not found,
    /// stderr says it is skipped and names the folder used instead; it says the game runs on
    /// built-in content only when no folder is found at all.
    pub fn resolved_assets_dirs(&self) -> Vec<PathBuf> {
        let mut dirs: Vec<PathBuf> = Vec::new();
        let mut seen: Vec<PathBuf> = Vec::new();
        let mut add = |dir: PathBuf| {
            let key = std::fs::canonicalize(&dir).unwrap_or_else(|_| dir.clone());
            if !seen.contains(&key) {
                seen.push(key);
                dirs.push(dir);
            }
        };
        let first = self.first_assets_dir();
        let first_found = first.is_some();
        if let Some(first) = first {
            add(first);
        } else if let Some(explicit) = &self.assets_dir {
            eprintln!("manifold-app: --assets folder '{}' does not exist; it is skipped", explicit.display());
        }
        for dir in &self.extra_assets_dirs {
            if dir.is_dir() {
                add(dir.clone());
            } else {
                eprintln!("manifold-app: --assets folder '{}' does not exist; it is skipped", dir.display());
            }
        }
        if let Some(list) = std::env::var_os(ASSETS_DIR_ENV) {
            for dir in std::env::split_paths(&list).filter(|d| !d.as_os_str().is_empty()) {
                if dir.is_dir() {
                    add(dir);
                } else {
                    eprintln!(
                        "manifold-app: {ASSETS_DIR_ENV} folder '{}' does not exist; it is skipped",
                        dir.display()
                    );
                }
            }
        }
        match dirs.first() {
            None => report_no_assets_dir(),
            Some(used) if !first_found => {
                eprintln!("manifold-app: using assets from {} (the next folder of the search path)", used.display());
            }
            Some(_) => {}
        }
        dirs
    }
}

fn report_no_assets_dir() {
    eprintln!(
        "manifold-app: no assets folder found (set {ASSETS_DIR_ENV} or pass --assets <dir>); using built-in content"
    );
}

/// Where [`find_assets_dir`] found the assets folder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AssetsDirSource {
    /// [`AppOptions::assets_dir`] / `--assets`.
    Explicit,
    /// The `MANIFOLD_ASSETS_DIR` environment variable.
    Env,
    /// `assets` in the working directory (the default).
    WorkingDir,
    /// `assets` beside the executable or in one of its parent folders.
    NearExecutable,
}

impl AssetsDirSource {
    fn describe(self) -> &'static str {
        match self {
            Self::Explicit => "--assets",
            Self::Env => ASSETS_DIR_ENV,
            Self::WorkingDir => "working directory",
            Self::NearExecutable => "found next to the executable",
        }
    }
}

/// Pure search behind [`AppOptions::resolved_assets_dir`]: the explicit folder, then `env`,
/// then `cwd/assets`, then `assets` in the executable's folder and up to six parents.
pub fn find_assets_dir(
    explicit: Option<&Path>,
    env: Option<&Path>,
    cwd: &Path,
    exe: Option<&Path>,
) -> Option<(PathBuf, AssetsDirSource)> {
    if let Some(p) = explicit {
        return p.is_dir().then(|| (p.to_path_buf(), AssetsDirSource::Explicit));
    }
    if let Some(p) = env
        && p.is_dir()
    {
        return Some((p.to_path_buf(), AssetsDirSource::Env));
    }
    let local = cwd.join("assets");
    if local.is_dir() {
        return Some((local, AssetsDirSource::WorkingDir));
    }
    let mut dir = exe.and_then(Path::parent);
    for _ in 0..7 {
        let Some(d) = dir else { break };
        let cand = d.join("assets");
        if cand.is_dir() {
            return Some((cand, AssetsDirSource::NearExecutable));
        }
        dir = d.parent();
    }
    None
}

fn parse_wh(s: &str) -> Option<(u32, u32)> {
    let (a, b) = s.split_once('x').or_else(|| s.split_once('X'))?;
    let (w, h) = (a.parse().ok()?, b.parse().ok()?);
    (w > 0 && h > 0).then_some((w, h))
}

/// Advance `game` by one frame: [`ManifoldGame::before_step`] (which may rewrite `input`),
/// [`manifold_gameplay::GameSession::step`], [`ManifoldGame::on_tick`], and
/// [`ManifoldGame::on_level_loaded`] if [`ManifoldGame::world_generation`] changed during the
/// frame. Returns the session's step output.
pub fn tick_game<G: ManifoldGame + ?Sized>(game: &mut G, input: PlayerInput, dt: f32) -> SessionStepOut {
    tick_game_players(game, std::slice::from_ref(&input), dt)
}

/// [`tick_game`] for every local player: `inputs[i]` drives player `i` (missing entries mean no
/// input). [`ManifoldGame::before_step_players`] gets one input per player in the session (at
/// least one) and may rewrite them, then [`manifold_gameplay::GameSession::step_players`],
/// [`ManifoldGame::on_tick`] and [`ManifoldGame::on_level_loaded`] run as in `tick_game`, which
/// is this function with player 0's input alone. When the level changed and the new session
/// has fewer players than the old one had (a game that builds a new session itself, without a
/// [`manifold_gameplay::LevelManager`]), the missing guests are added
/// ([`ensure_local_players`]) before `on_level_loaded`, so the hook sees every player.
///
/// Players keep their view across such a level change: each player's
/// [`manifold_gameplay::PlayerView`] is copied before `before_step_players` (which may replace the
/// session) and again right after the step while the generation is unchanged (so a
/// `toggle_view` pressed in this frame counts; `on_tick` may replace the session after it). When
/// the level changed, every player of the new session whose view is still
/// `PlayerView::default()` gets its copied view back (fully out, `snap_view`), after the guests
/// are added and before `on_level_loaded`, so the game has the last word. A session replaced
/// outside this function, or without a new [`ManifoldGame::world_generation`], keeps no view.
pub fn tick_game_players<G: ManifoldGame + ?Sized>(game: &mut G, inputs: &[PlayerInput], dt: f32) -> SessionStepOut {
    let gen_before = game.world_generation();
    let players_before = game.session().player_count();
    let mut views = player_views(game);
    let mut inputs = inputs.to_vec();
    inputs.resize(players_before.max(1), PlayerInput::default());
    game.before_step_players(&mut inputs, dt);
    let out = game.session_mut().step_players(&inputs, dt);
    if game.world_generation() == gen_before {
        views = player_views(game);
    }
    game.on_tick(&out.events, dt);
    if game.world_generation() != gen_before {
        ensure_local_players(game, players_before);
        restore_player_views(game, &views);
        game.on_level_loaded();
    }
    out
}

/// Every local player's view (`None` past the last player). No allocation.
fn player_views<G: ManifoldGame + ?Sized>(game: &G) -> [Option<PlayerView>; MAX_PLAYERS] {
    let sess = game.session();
    std::array::from_fn(|i| (i < sess.player_count()).then(|| sess.player(i).view))
}

/// Give each player of a new session whose view is still the default its view from `views`,
/// fully out.
fn restore_player_views<G: ManifoldGame + ?Sized>(game: &mut G, views: &[Option<PlayerView>; MAX_PLAYERS]) {
    let sess = game.session_mut();
    for (i, v) in views.iter().enumerate().take(sess.player_count()) {
        if let Some(v) = *v {
            let p = sess.player_mut(i);
            if p.view == PlayerView::default() && v != p.view {
                p.view = v;
                p.snap_view();
            }
        }
    }
}

/// Put every local player whose view is not `locked` in `mode`, snapped fully out
/// (`snap_view`); locked players are left alone and named once on stderr. The app calls this
/// at start-up with [`AppOptions::start_view`].
pub fn apply_start_view<G: ManifoldGame + ?Sized>(game: &mut G, mode: ViewMode) {
    let sess = game.session_mut();
    let mut skipped = Vec::new();
    for i in 0..sess.player_count() {
        let p = sess.player_mut(i);
        if p.view.locked {
            skipped.push(i.to_string());
        } else {
            p.view.mode = mode;
            p.snap_view();
        }
    }
    if !skipped.is_empty() {
        let flag = match mode {
            ViewMode::ThirdPerson => "--third-person",
            ViewMode::FirstPerson => "--first-person",
        };
        eprintln!("manifold-app: {flag} left local player(s) {} alone: the game locks their view", skipped.join(", "));
    }
}

/// Start-up players: `ensure_local_players(game, opts.local_players)` when it is above 1, then
/// `apply_start_view(game, mode)` when `opts.start_view` is `Some(mode)`.
fn start_local_players<G: ManifoldGame + ?Sized>(game: &mut G, opts: &AppOptions) {
    if opts.local_players > 1 {
        ensure_local_players(game, opts.local_players);
    }
    if let Some(mode) = opts.start_view {
        apply_start_view(game, mode);
    }
}

/// Give the session `players` local players (1 to [`MAX_PLAYERS`]): missing guests are added
/// next to player 0 ([`manifold_gameplay::GameSession::default_guest_spawn`]); existing ones
/// are kept. The app calls this at start-up and after every level change when
/// [`AppOptions::local_players`] is above 1. A new guest copies player 0's view; after a level
/// change inside [`tick_game_players`] the guests added here then get their own previous view
/// back from the copies that function keeps.
pub fn ensure_local_players<G: ManifoldGame + ?Sized>(game: &mut G, players: usize) {
    let sess = game.session_mut();
    while sess.player_count() < players.min(MAX_PLAYERS) {
        let spawn = sess.default_guest_spawn(sess.player_count());
        if let Err(e) = sess.add_guest(spawn) {
            eprintln!("manifold-app: could not add local player {}: {e}", sess.player_count());
            break;
        }
    }
}

/// Run `game` for `frames` frames at [`HEADLESS_DT`] without a GPU: each frame `script` gets
/// the game and the frame index (to stage the scene) and returns that frame's input, the game
/// is advanced with [`tick_game`], and `each_frame` is called with the game, the frame index,
/// the step output and whether the level was replaced since the previous frame.
pub fn drive_scripted_frames<G, S, F>(game: &mut G, frames: u32, mut script: S, each_frame: F)
where
    G: ManifoldGame,
    S: FnMut(&mut G, u32) -> PlayerInput,
    F: FnMut(&mut G, u32, &SessionStepOut, bool),
{
    drive_scripted_frames_players(game, frames, |g, f| vec![script(g, f)], each_frame);
}

/// [`drive_scripted_frames`] for local multiplayer: `script` returns one [`PlayerInput`] per
/// player (index `i` drives player `i`; missing entries mean no input) and the game is
/// advanced with [`tick_game_players`].
pub fn drive_scripted_frames_players<G, S, F>(game: &mut G, frames: u32, mut script: S, mut each_frame: F)
where
    G: ManifoldGame,
    S: FnMut(&mut G, u32) -> Vec<PlayerInput>,
    F: FnMut(&mut G, u32, &SessionStepOut, bool),
{
    let mut generation = game.world_generation();
    for frame in 0..frames {
        let inputs = script(game, frame);
        let out = tick_game_players(game, &inputs, HEADLESS_DT);
        let now = game.world_generation();
        let level_changed = now != generation;
        generation = now;
        each_frame(game, frame, &out, level_changed);
    }
}

/// What [`verify_world`] found. [`VerifyReport::ok`] is true when validation has no errors, no
/// pose was bad and every parity check that ran matched at least 99.5 % (the `manifold agree`
/// threshold).
#[derive(Clone, Debug)]
pub struct VerifyReport {
    pub validation: manifold_core::validate::Report,
    /// The unfolded topology map around the spawn (`map.png` in `out_dir`); `None` when the
    /// world has validation errors (nothing is rendered then).
    pub map_png: Option<std::path::PathBuf>,
    /// Per usable pose: the CPU/GPU primary-ray parity and the screenshot path (`shot_<i>.png`,
    /// `i` the pose's index in the `poses` argument); both `None` when there is no GPU.
    pub poses: Vec<(manifold_core::world::Pose, Option<manifold_render::ParityReport>, Option<std::path::PathBuf>)>,
    /// Poses that could not be used (index in the `poses` argument and the reason): a cell out
    /// of range, a non-finite value, or `x` / `y` outside `0..=1`.
    pub bad_poses: Vec<(usize, String)>,
    /// GPU adapter used (`"<name> [<backend>]"`), or why the GPU checks were skipped (`"no GPU:
    /// ..."`, or `"skipped: world has validation errors"`).
    pub gpu: Result<String, String>,
}

impl VerifyReport {
    /// No validation errors, no bad pose, and every parity check that ran at least 99.5 %. GPU
    /// checks that were skipped for lack of a GPU do not fail it.
    pub fn ok(&self) -> bool {
        self.validation.ok()
            && self.bad_poses.is_empty()
            && self.poses.iter().all(|(_, parity, _)| parity.is_none_or(|p| p.agreement_ratio >= 0.995))
    }
}

/// The `validate` / `map` / `agree` / `shot` loop of AGENTS.md section 4 for a world built in
/// code, as `manifold validate|map|agree|shot --world <file>` runs it on a saved world.
///
/// Validates `world` first; if that has errors nothing else runs or is written (a NaN or empty
/// world never reaches the light bake or the tracer). Otherwise writes `map.png` (the unfolded
/// map around the spawn, depth 10, 768 px) into `out_dir` (created), checks each pose (`poses`
/// empty means the spawn) and, when a GPU is available, measures CPU/GPU parity from it
/// (320x180) and renders `shot_<i>.png` (640x360, 4 frames, no HUD) in a session built with the
/// starter assets and [`PostProfile::CleanModern`]. Without a GPU the GPU parts are skipped and
/// reported in [`VerifyReport::gpu`], not failed. `Err` only for errors writing files; a failing
/// world is `Ok` with [`VerifyReport::ok`] false.
pub fn verify_world(
    world: &manifold_core::world::World,
    poses: &[manifold_core::world::Pose],
    out_dir: &std::path::Path,
    backend: manifold_render::BackendPreference,
) -> Result<VerifyReport, String> {
    let mut report = VerifyReport {
        validation: manifold_core::validate(world),
        map_png: None,
        poses: Vec::new(),
        bad_poses: Vec::new(),
        gpu: Err("skipped: world has validation errors".into()),
    };
    if !report.validation.ok() {
        return Ok(report);
    }

    let spawn = [world.meta.spawn];
    let poses = if poses.is_empty() { &spawn[..] } else { poses };
    let mut good = Vec::new();
    for (i, p) in poses.iter().enumerate() {
        if (p.cell as usize) >= world.len() {
            report.bad_poses.push((i, format!("cell {} is out of range (cells={})", p.cell, world.len())));
        } else if !(p.x.is_finite() && p.y.is_finite() && p.yaw.is_finite()) {
            report.bad_poses.push((i, format!("non-finite value (x={}, y={}, yaw={})", p.x, p.y, p.yaw)));
        } else if !(0.0..=1.0).contains(&p.x) || !(0.0..=1.0).contains(&p.y) {
            report.bad_poses.push((i, format!("x={} y={} is outside the cell (0..=1)", p.x, p.y)));
        } else {
            good.push((i, *p));
        }
    }

    std::fs::create_dir_all(out_dir).map_err(|e| format!("cannot create '{}': {e}", out_dir.display()))?;
    let map_path = out_dir.join("map.png");
    let png = manifold_render::render_unfolded_map_png(world, world.meta.spawn.cell, 10, 768)?;
    std::fs::write(&map_path, png).map_err(|e| format!("cannot write '{}': {e}", map_path.display()))?;
    report.map_png = Some(map_path);

    let ctx = match manifold_render::create_headless_context(backend) {
        Ok(ctx) => ctx,
        Err(e) => {
            report.gpu = Err(format!("no GPU: {e}"));
            report.poses = good.into_iter().map(|(_, p)| (p, None, None)).collect();
            return Ok(report);
        }
    };
    report.gpu = Ok(format!("{} [{}]", ctx.report.name, ctx.report.backend));

    let mut session = manifold_gameplay::GameSession::new(
        world.clone(),
        manifold_assets::AssetRegistry::builtin_starter(),
        manifold_core::view::PostProfile::CleanModern,
    );
    let mut parity_renderer = manifold_render::Renderer::new(
        &ctx.device,
        &ctx.queue,
        &ctx.info,
        wgpu::TextureFormat::Rgba8Unorm,
        manifold_render::RenderConfig {
            output_size: (320, 180),
            upscale_mode: manifold_render::UpscaleMode::Bilinear,
            ..manifold_render::RenderConfig::default()
        },
    );
    parity_renderer.upload_cells(&ctx.device, &ctx.queue, &session.gpu_cells);
    let mut shot_renderer = manifold_render::Renderer::new(
        &ctx.device,
        &ctx.queue,
        &ctx.info,
        wgpu::TextureFormat::Rgba8Unorm,
        manifold_render::RenderConfig { output_size: (640, 360), ..manifold_render::RenderConfig::default() },
    );
    upload_session_assets(&mut shot_renderer, &ctx.device, &ctx.queue, &session);

    for (i, pose) in good {
        session.player.pose = pose;
        session.player.phys.z = session.world.cell(pose.cell).floor.at(pose.x, pose.y);
        session.player.phys.vel = [0.0; 3];
        session.player.phys.grounded = true;
        let camera = session.player.camera(&session.world);
        let parity = parity_renderer.check_cpu_gpu_parity(&ctx.device, &ctx.queue, &session.world, camera);

        let (meshes, sprites) = session.build_visual_entities();
        let dyn_lights = session.build_dynamic_lights();
        let mut frame = (Vec::new(), 0, 0);
        for f in 0..4 {
            let scene = manifold_render::FrameScene {
                world: Some(&session.world),
                camera,
                flashlight: session.flashlight_state(),
                sprites: &sprites,
                meshes: Some(&meshes),
                dynamic_lights: &dyn_lights,
                sky: session.world.meta.sky,
                fog_color: session.world.meta.fog_color,
                fog_density: session.world.meta.fog_density,
                light_color: session.world.meta.light_color,
                time_secs: session.elapsed_secs,
                post: session.post,
                reset_history: f == 0,
                ..manifold_render::FrameScene::default()
            };
            frame = shot_renderer.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
        }
        session.recycle_visual_entities(meshes);
        let image = manifold_assets::AtlasImage { width: frame.1, height: frame.2, rgba: frame.0 };
        let shot_path = out_dir.join(format!("shot_{i}.png"));
        std::fs::write(&shot_path, image.encode_png()?)
            .map_err(|e| format!("cannot write '{}': {e}", shot_path.display()))?;
        report.poses.push((pose, Some(parity), Some(shot_path)));
    }
    Ok(report)
}

/// Run a [`ManifoldGame`] either in a live interactive window or headlessly if `--headless-shot` was passed.
///
/// The window draws on every pass while it has focus, every [`THROTTLED_REDRAW_INTERVAL`] while
/// it does not, and not at all while minimized or hidden ([`redraw_policy`]).
///
/// Returns `Err` with a readable message when the window, surface, GPU adapter or device
/// cannot be created.
pub fn run_game<G: ManifoldGame + 'static>(mut game: G, opts: AppOptions) -> Result<(), String> {
    if let Some(dir) = &opts.export_audio {
        let report = export_game_audio(&mut game, EXPORT_AUDIO_FRAMES, dir)?;
        let assets = opts.resolved_assets_dirs();
        print!("{}", export_audio::describe_audio_export(&report, dir, EXPORT_AUDIO_FRAMES, &assets));
        return Ok(());
    }
    if let Some(secs) = opts.simulate_secs {
        let stats = run_headless_simulate(&mut game, &opts, secs, |_, _| Vec::new());
        let p = &game.session().player;
        println!(
            "Simulated {} frames ({:.2}s) headless: tick med={:.2}ms p90={:.2}ms | visual_build med={:.2}ms p90={:.2}ms | player cell={} pos=({:.2},{:.2}) hp={:.0} status={:?}",
            stats.frames,
            stats.sim_secs,
            stats.median_tick_ms(),
            stats.p90_tick_ms(),
            stats.median_visual_ms(),
            stats.p90_visual_ms(),
            p.pose.cell,
            p.pose.x,
            p.pose.y,
            p.health,
            game.session().status,
        );
        return Ok(());
    }
    if let Some(shot_path) = opts.headless_shot.clone() {
        let frames = opts.shot_frames.clamp(1, MAX_SHOT_FRAMES);
        if opts.local_players > 1 {
            return run_scripted_shot_players(&mut game, &opts, frames, |_, _| Vec::new(), &shot_path);
        }
        return run_scripted_shot(&mut game, &opts, frames, |_, _| PlayerInput::default(), &shot_path);
    }

    let event_loop = EventLoop::new().map_err(|e| format!("failed creating event loop: {e}"))?;
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut runner = WindowRunner::new(game, opts);
    event_loop.run_app(&mut runner).map_err(|e| format!("event loop error: {e}"))?;
    match runner.startup_error.take() {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

/// Prepare the physical pipelines when `renderer.config.shading` asks for them and they are not
/// ready. Prints nothing and changes no setting: on refusal `prepare_physical` remembers the
/// error and returns it again at once, and `render_frame`'s warned-once message (which carries
/// the refusal text) is the only message. The renderer then renders stylised.
pub fn ensure_shading_ready(renderer: &mut Renderer, device: &wgpu::Device, downlevel: wgpu::DownlevelFlags) {
    if renderer.config.shading == ShadingModel::Physical && !renderer.physical_ready() {
        let _ = renderer.prepare_physical(device, downlevel);
    }
}

/// Tell the game's session which shading model `renderer` draws with
/// ([`manifold_gameplay::GameSession::shading`]). The runners call it once the renderer exists,
/// before the first `before_step`, and again every frame (a game may build a new session, or
/// change `config.shading` in `adjust_render_config`).
fn sync_session_shading<G: ManifoldGame + ?Sized>(game: &mut G, renderer: &Renderer) {
    let active = renderer.active_shading();
    if game.session().shading != active {
        game.session_mut().shading = active;
    }
}

fn upload_session_assets(
    renderer: &mut Renderer,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    sess: &manifold_gameplay::GameSession,
) {
    renderer.upload_cells(device, queue, &sess.gpu_cells);
    let _ = renderer.upload_mesh_assets(device, queue, &sess.assets);
    // Always: a level without material overrides clears the previous level's.
    renderer.upload_material_overrides(device, queue, &sess.assets);
    renderer.upload_vfx_atlases(device, queue, &sess.assets);
    renderer.upload_placed_decals(device, queue, sess.placed_decals());
}

/// Hand the session's sky assets ([`manifold_gameplay::GameSession::sky_backdrop`] and
/// `sky_environment`) to a view's renderer. Called every frame: the renderer does nothing while
/// they are the `Arc`s it already has.
fn sync_sky_assets(renderer: &mut Renderer, sess: &manifold_gameplay::GameSession) {
    renderer.set_backdrop_shared(sess.sky_backdrop.clone());
    renderer.set_environment_map(sess.sky_environment.clone());
}

/// Re-upload the mesh texture array when the registry gained layers at runtime
/// (`AssetRegistry::add_mesh` / `add_texture_layer`) since `*uploaded` was recorded.
fn sync_mesh_textures(
    renderer: &mut Renderer,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    sess: &manifold_gameplay::GameSession,
    uploaded: &mut u64,
) {
    // All four counters only grow, so their sum changes whenever any array or the material table does.
    let rev = sess.assets.mesh_textures_revision()
        + sess.assets.large_mesh_textures_revision()
        + sess.assets.huge_mesh_textures_revision()
        + sess.assets.mesh_materials_revision();
    if rev != *uploaded {
        *uploaded = rev;
        // The registry only appends layers: upload just the new ones.
        let _ = renderer.append_mesh_assets(device, queue, &sess.assets);
    }
    // Sprite kinds and decals added at runtime, and placed decals (the renderer remembers the
    // revisions it drew).
    renderer.sync_vfx_atlases(device, queue, &sess.assets);
    renderer.sync_placed_decals(device, queue, sess.decals_revision(), sess.placed_decals());
    // Material overrides set or cleared from game code: only the changed layers are written.
    renderer.sync_material_overrides(device, queue, &sess.assets);
}

fn upload_dirty_cells(
    renderer: &mut Renderer,
    queue: &wgpu::Queue,
    sess: &manifold_gameplay::GameSession,
    dirty: &[manifold_core::world::CellId],
) {
    for &cid in dirty {
        let idx = cid as usize;
        if idx < sess.gpu_cells.len() {
            renderer.update_cells_subrange(queue, idx, &sess.gpu_cells[idx..idx + 1]);
        }
    }
}

fn frame_scene<'a>(
    sess: &'a manifold_gameplay::GameSession,
    meshes: &'a manifold_assets::MeshGpuFrame,
    sprites: &'a [manifold_core::view::SpriteInst],
    dyn_lights: &'a [manifold_render::DynamicLightInput],
    overlay: Option<&'a [u8]>,
    reset_history: bool,
    view: usize,
) -> FrameScene<'a> {
    FrameScene {
        world: Some(&sess.world),
        camera: sess.view_camera(view),
        flashlight: sess.flashlight_state_for(view),
        sprites,
        meshes: Some(meshes),
        dynamic_lights: dyn_lights,
        sky: sess.world.meta.sky,
        fog_color: sess.world.meta.fog_color,
        fog_density: sess.world.meta.fog_density,
        light_color: sess.world.meta.light_color,
        time_secs: sess.elapsed_secs,
        // Physical frames start from physical post defaults (`GameSession::frame_post`).
        post: sess.frame_post(),
        // The session HUD is player 0's; a guest's view shows only its overlay.
        hud: (view == 0).then_some(&sess.hud),
        hud_overlay_rgba: overlay,
        hud_overlay_revision: None,
        hud_overlay_dirty: None,
        reset_history,
        view_player: view as u8,
    }
}

/// Work done by a scripted shot (see [`run_scripted_shot_with_stats`]).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ScriptedShotStats {
    /// Frames simulated and rendered.
    pub frames: u32,
    /// CPU HUD overlays drawn (one per view on the last frame).
    pub hud_draws: u32,
    /// GPU frames read back to the CPU.
    pub readbacks: u32,
    /// Wall time of each frame in seconds: the script, the tick, the uploads, the render and
    /// the wait for the GPU; the last frame also includes the HUD draw and the read-back.
    /// [`ScriptedShotStats::frame_timings`] splits it.
    pub frame_secs: Vec<f32>,
    /// Size the last frame was traced at (player 0's view), before upscaling.
    pub last_render_size: (u32, u32),
    /// Where each frame's time went, one entry per frame: the CPU parts of `frame_secs`, the
    /// mesh-frame build, and the GPU time of every render pass
    /// ([`ScriptedShotStats::gpu_pass_summary`] and [`ScriptedShotStats::timing_report`]
    /// summarise them).
    pub frame_timings: Vec<ShotFrameTimings>,
    /// Whether the device can time render passes (`TIMESTAMP_QUERY`; `MANIFOLD_GPU_TIMESTAMPS=off`
    /// turns it off). When false, every [`ShotFrameTimings::gpu_passes`] is empty.
    pub gpu_timing_supported: bool,
}

impl ScriptedShotStats {
    /// `frame_secs` sorted from fastest to slowest.
    fn sorted_frame_secs(&self) -> Vec<f32> {
        let mut v = self.frame_secs.clone();
        v.sort_by(f32::total_cmp);
        v
    }

    /// Median of `frame_secs` (the mean of the two middle values for an even count; 0 when
    /// empty).
    pub fn median_frame_secs(&self) -> f32 {
        let v = self.sorted_frame_secs();
        let n = v.len();
        match n {
            0 => 0.0,
            _ if n % 2 == 1 => v[n / 2],
            _ => 0.5 * (v[n / 2 - 1] + v[n / 2]),
        }
    }

    /// 90th percentile of `frame_secs` (nearest rank: the `ceil(0.9 * n)`-th fastest frame;
    /// 0 when empty).
    pub fn p90_frame_secs(&self) -> f32 {
        let v = self.sorted_frame_secs();
        if v.is_empty() {
            return 0.0;
        }
        let rank = (v.len() * 9).div_ceil(10).max(1);
        v[rank - 1]
    }
}

fn percentile_ms(samples_secs: &[f32], p90: bool) -> f32 {
    if samples_secs.is_empty() {
        return 0.0;
    }
    let mut v = samples_secs.to_vec();
    v.sort_by(f32::total_cmp);
    let secs = if p90 {
        let rank = (v.len() * 9).div_ceil(10).max(1);
        v[rank - 1]
    } else if v.len() % 2 == 1 {
        v[v.len() / 2]
    } else {
        0.5 * (v[v.len() / 2 - 1] + v[v.len() / 2])
    };
    secs * 1000.0
}

/// Timings collected by [`run_headless_simulate`] (`--simulate <secs>`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SimulateStats {
    /// Total simulated frames.
    pub frames: u32,
    /// Total simulated game seconds (`frames * HEADLESS_DT`).
    pub sim_secs: f32,
    /// Wall time (seconds) spent inside [`tick_game_players`] each frame.
    pub tick_secs: Vec<f32>,
    /// Wall time (seconds) spent inside [`manifold_gameplay::GameSession::build_visual_entities`] each frame.
    pub visual_build_secs: Vec<f32>,
}

impl SimulateStats {
    pub fn median_tick_ms(&self) -> f32 {
        percentile_ms(&self.tick_secs, false)
    }
    pub fn p90_tick_ms(&self) -> f32 {
        percentile_ms(&self.tick_secs, true)
    }
    pub fn median_visual_ms(&self) -> f32 {
        percentile_ms(&self.visual_build_secs, false)
    }
    pub fn p90_visual_ms(&self) -> f32 {
        percentile_ms(&self.visual_build_secs, true)
    }
}

/// Run `game` headlessly without a GPU for `secs` of game time (`HEADLESS_DT` per step),
/// timing both gameplay simulation (`tick_game_players`) and CPU scene extraction
/// (`build_visual_entities`) on every frame.
pub fn run_headless_simulate<G, S>(game: &mut G, opts: &AppOptions, secs: f32, mut script: S) -> SimulateStats
where
    G: ManifoldGame,
    S: FnMut(&mut G, u32) -> Vec<PlayerInput>,
{
    let frames = if secs.is_finite() && secs > 0.0 { ((secs / HEADLESS_DT).ceil() as u32).max(1) } else { 1 };
    let mut stats = SimulateStats {
        frames: 0,
        sim_secs: 0.0,
        tick_secs: Vec::with_capacity(frames as usize),
        visual_build_secs: Vec::with_capacity(frames as usize),
    };
    start_local_players(game, opts);
    let audio = AudioEngine::silent();
    for frame in 0..frames {
        let inputs = script(game, frame);
        let t0 = Instant::now();
        let _ = tick_game_players(game, &inputs, HEADLESS_DT);
        game.sync_audio(&audio);
        stats.tick_secs.push(t0.elapsed().as_secs_f32());

        let t1 = Instant::now();
        let (meshes, _) = game.session().build_visual_entities();
        game.session().recycle_visual_entities(meshes);
        stats.visual_build_secs.push(t1.elapsed().as_secs_f32());

        stats.frames += 1;
        stats.sim_secs += HEADLESS_DT;
    }
    stats
}

/// Drive `game` headlessly for `frames` frames with scripted input and save the last frame to
/// `path` as a PNG.
///
/// Each frame, `script` gets the game and the frame index and returns that frame's
/// [`PlayerInput`]; it can also stage the scene (move the player, open a dialogue, change
/// cells). The game is advanced with [`tick_game`] at [`HEADLESS_DT`], queued audio is drained
/// into a silent [`AudioEngine`], `ManifoldGame::adjust_render_config` adjusts the renderer
/// (with [`FrameStats`] of the shot's size and the fixed step; [`AppOptions::target_fps`] is
/// not used, so shots stay deterministic, unless [`AppOptions::headless_frame_timing`] asks for
/// a measured or simulated frame time), changed cells are re-uploaded, a level switch
/// re-uploads the whole session, and every frame is rendered (so temporal effects settle). Only the last
/// frame, the one saved, gets the HUD overlay (drawn on the CPU) and is read back from the
/// GPU; the earlier ones are rendered without a HUD into an offscreen target, and each frame
/// waits for the GPU before the next starts. [`run_scripted_shot_with_stats`] also returns
/// the work done and the time of each frame. `--headless-shot` calls this with 4 frames of
/// empty input. With [`AppOptions::start_view`] set, [`apply_start_view`] runs before the first
/// frame (no guests are added here).
pub fn run_scripted_shot<G, S>(
    game: &mut G,
    opts: &AppOptions,
    frames: u32,
    script: S,
    path: &Path,
) -> Result<(), String>
where
    G: ManifoldGame,
    S: FnMut(&mut G, u32) -> PlayerInput,
{
    run_scripted_shot_with_stats(game, opts, frames, script, path).map(|_| ())
}

/// [`run_scripted_shot`], returning what it did ([`ScriptedShotStats`]: frames, HUD draws,
/// read-backs, per-frame wall times and, per frame, the CPU parts and the GPU time of every
/// render pass). Per-pass GPU timing is on for the whole shot; it changes no pixel.
pub fn run_scripted_shot_with_stats<G, S>(
    game: &mut G,
    opts: &AppOptions,
    frames: u32,
    script: S,
    path: &Path,
) -> Result<ScriptedShotStats, String>
where
    G: ManifoldGame,
    S: FnMut(&mut G, u32) -> PlayerInput,
{
    let mut stats = ScriptedShotStats::default();
    let supersample = shot_supersample_factor(opts);
    if supersample != opts.shot_supersample.max(1) {
        eprintln!(
            "manifold-app: --shot-supersample {} lowered to {supersample} for a {}x{} shot",
            opts.shot_supersample, opts.initial_size.0, opts.initial_size.1
        );
    }
    let big_opts;
    let opts = if supersample > 1 {
        big_opts = supersampled_options(opts, supersample);
        &big_opts
    } else {
        opts
    };
    let ctx = create_headless_context(opts.backend)?;
    let mut cfg = opts.render_config;
    cfg.output_size = opts.initial_size;

    let downlevel = ctx.adapter.get_downlevel_capabilities().flags;
    let mut renderer = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, cfg);
    renderer.set_gpu_timing(true);
    stats.gpu_timing_supported = renderer.gpu_timing_supported();
    ensure_shading_ready(&mut renderer, &ctx.device, downlevel);
    sync_session_shading(game, &renderer);
    upload_session_assets(&mut renderer, &ctx.device, &ctx.queue, game.session());
    let mut mesh_tex_rev = game.session().assets.mesh_textures_revision();
    let audio = AudioEngine::silent();

    // Every frame is rendered into this target (temporal effects need the early ones); only the
    // last is read back.
    let shot_target = ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("manifold-scripted-shot-frames"),
        size: wgpu::Extent3d {
            width: cfg.output_size.0.max(1),
            height: cfg.output_size.1.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let shot_view = shot_target.create_view(&wgpu::TextureViewDescriptor::default());
    let (out_w, out_h) = (cfg.output_size.0.max(1), cfg.output_size.1.max(1));

    let ui = UiController::new();
    let mut rgba = Vec::new();
    let mut render_error: Option<String> = None;
    let frames = frames.max(1);
    if let Some(mode) = opts.start_view {
        apply_start_view(game, mode);
    }
    let mut clock = shot_timing::HeadlessClock::new(opts);
    let mut frame_start = Instant::now();
    drive_scripted_frames(game, frames, script, |game, frame_i, out, level_changed| {
        game.sync_audio(&audio);
        // The script and the tick ran before this callback.
        let mut lap = shot_timing::Lap::start_at(frame_start);
        let mut timing = ShotFrameTimings { script_tick_secs: lap.lap(), ..ShotFrameTimings::default() };
        // The game's render settings for this frame (`--target-fps` acts only with
        // `AppOptions::headless_frame_timing`).
        let status = game.session().status;
        let frame_stats = clock.begin_frame(opts.initial_size, &mut renderer, status);
        renderer.config = game_render_config(game, renderer.config, &frame_stats);
        ensure_shading_ready(&mut renderer, &ctx.device, downlevel);
        sync_session_shading(game, &renderer);
        let sess = game.session();
        if level_changed {
            upload_session_assets(&mut renderer, &ctx.device, &ctx.queue, sess);
        } else {
            upload_dirty_cells(&mut renderer, &ctx.queue, sess, &out.dirty_cells);
        }
        sync_mesh_textures(&mut renderer, &ctx.device, &ctx.queue, sess, &mut mesh_tex_rev);
        sync_sky_assets(&mut renderer, sess);
        timing.upload_secs = lap.lap();
        let (meshes, sprites) = sess.build_visual_entities();
        let dyn_lights = sess.build_dynamic_lights();
        timing.visual_build_secs = lap.lap();
        timing.frame_build = sess.assets.frame_build_stats();
        timing.add_frame_build(sess.assets.frame_build_timings());
        let reset_history = frame_i == 0 || level_changed;
        let last = frame_i + 1 == frames;
        // Only the last frame is kept: earlier ones draw no HUD (`hud: None` also stops the
        // renderer drawing the built-in HUD on the CPU) and are not read back.
        let ui_rgba = last.then(|| {
            let ui_ctx = sess.build_ui_context(Vec::new(), UiSettingsSnapshot::default(), None);
            ui.render_rgba(&ui_ctx, cfg.output_size.0, cfg.output_size.1)
        });
        if last {
            stats.hud_draws += 1;
            timing.hud_secs = lap.lap();
        }
        let overlay = ui_rgba.as_deref().filter(|_| renderer.config.debug_view == DebugView::None);
        let mut scene = frame_scene(sess, &meshes, &sprites, &dyn_lights, overlay, reset_history, 0);
        if !last {
            scene.hud = None;
        }
        let mut enc = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("manifold-scripted-shot-frame") });
        renderer.render_frame(&ctx.device, &ctx.queue, &mut enc, &shot_view, &scene);
        sess.recycle_visual_entities(meshes);
        timing.encode_secs = lap.lap();
        ctx.queue.submit([enc.finish()]);
        // Wait for the GPU on every frame: nothing piles up over long shots, and the frame time
        // includes the GPU's work.
        if let Err(e) = ctx.device.poll(wgpu::PollType::wait_indefinitely())
            && render_error.is_none()
        {
            render_error = Some(format!("waiting for the GPU failed: {e}"));
        }
        timing.gpu_wait_secs = lap.lap();
        if last {
            match read_back_rgba8(&ctx.device, &ctx.queue, &shot_target, out_w, out_h) {
                Ok(pixels) => rgba = pixels,
                Err(e) => {
                    render_error.get_or_insert(e);
                }
            }
            stats.readbacks += 1;
            timing.readback_secs = lap.lap();
        }
        timing.gpu_passes.extend(renderer.wait_gpu_pass_ms(&ctx.device));
        timing.render_size = renderer.render_size();
        stats.last_render_size = timing.render_size;
        stats.frames += 1;
        let wall_secs = frame_start.elapsed().as_secs_f32();
        stats.frame_secs.push(wall_secs);
        stats.frame_timings.push(timing);
        clock.end_frame(wall_secs);
        frame_start = Instant::now();
    });
    if let Some(e) = render_error {
        return Err(e);
    }

    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| format!("failed creating '{}': {e}", parent.display()))?;
    }
    let (out_w, out_h, rgba) = downsample_shot(out_w, out_h, &rgba, supersample);
    let img = AtlasImage { width: out_w, height: out_h, rgba };
    std::fs::write(path, img.encode_png()?).map_err(|e| format!("failed writing '{}': {e}", path.display()))?;
    println!(
        "Saved headless screenshot ({}x{}, {} frames, med={:.1}ms p90={:.1}ms) on {} [{}] using {} -> {}",
        out_w,
        out_h,
        frames.max(1),
        stats.median_frame_secs() * 1000.0,
        stats.p90_frame_secs() * 1000.0,
        ctx.report.name,
        ctx.report.backend,
        renderer.active_upscaler().as_str(),
        path.display()
    );
    println!("{}", stats.timing_report());
    Ok(stats)
}

/// [`run_scripted_shot`] for local multiplayer (split-screen without a window): the session
/// gets [`AppOptions::local_players`] players ([`ensure_local_players`], again after a level
/// change; then [`apply_start_view`] with [`AppOptions::start_view`] when set), `script` returns one [`PlayerInput`] per player each frame (see
/// [`drive_scripted_frames_players`]), and every view is drawn by its own [`Renderer`] (own
/// history and render size) into its rectangle of one `initial_size` image, with its own
/// player's HUD, exactly as the window does ([`split_screen_rects`] with
/// [`AppOptions::split`]). `ManifoldGame::adjust_render_config` runs once per frame on player
/// 0's settings and what it returns goes to every view. The last frame is saved to `path` as a PNG; only it draws the HUDs
/// (one per view) and is read back, and each frame waits for the GPU before the next starts.
/// [`run_scripted_shot_players_with_stats`] also returns the work done. `--headless-shot` with
/// `--players N` (N > 1) calls this with 4 frames of empty input.
pub fn run_scripted_shot_players<G, S>(
    game: &mut G,
    opts: &AppOptions,
    frames: u32,
    script: S,
    path: &Path,
) -> Result<(), String>
where
    G: ManifoldGame,
    S: FnMut(&mut G, u32) -> Vec<PlayerInput>,
{
    run_scripted_shot_players_with_stats(game, opts, frames, script, path).map(|_| ())
}

/// [`run_scripted_shot_players`], returning what it did ([`ScriptedShotStats`]).
pub fn run_scripted_shot_players_with_stats<G, S>(
    game: &mut G,
    opts: &AppOptions,
    frames: u32,
    script: S,
    path: &Path,
) -> Result<ScriptedShotStats, String>
where
    G: ManifoldGame,
    S: FnMut(&mut G, u32) -> Vec<PlayerInput>,
{
    let mut stats = ScriptedShotStats::default();
    let supersample = shot_supersample_factor(opts);
    if supersample != opts.shot_supersample.max(1) {
        eprintln!(
            "manifold-app: --shot-supersample {} lowered to {supersample} for a {}x{} shot",
            opts.shot_supersample, opts.initial_size.0, opts.initial_size.1
        );
    }
    let big_opts;
    let opts = if supersample > 1 {
        big_opts = supersampled_options(opts, supersample);
        &big_opts
    } else {
        opts
    };
    let players = opts.local_players.clamp(1, MAX_PLAYERS);
    start_local_players(game, opts);
    let ctx = create_headless_context(opts.backend)?;
    let (out_w, out_h) = (opts.initial_size.0.max(1), opts.initial_size.1.max(1));
    let rects = split_screen_rects(players, (out_w, out_h), opts.split);
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let downlevel = ctx.adapter.get_downlevel_capabilities().flags;
    let mut views: Vec<(Renderer, u64)> = rects
        .iter()
        .map(|rect| {
            let mut cfg = opts.render_config;
            cfg.output_size = (rect.w, rect.h);
            let mut r = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, format, cfg);
            r.set_gpu_timing(true);
            ensure_shading_ready(&mut r, &ctx.device, downlevel);
            upload_session_assets(&mut r, &ctx.device, &ctx.queue, game.session());
            (r, game.session().assets.mesh_textures_revision())
        })
        .collect();
    sync_session_shading(game, &views[0].0);
    stats.gpu_timing_supported = views[0].0.gpu_timing_supported();
    let target = ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("manifold-split-screen-shot"),
        size: wgpu::Extent3d { width: out_w, height: out_h, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let target_view = target.create_view(&wgpu::TextureViewDescriptor::default());
    let audio = AudioEngine::silent();
    let ui = UiController::new();
    let frames = frames.max(1);
    let mut clock = shot_timing::HeadlessClock::new(opts);
    let mut frame_start = Instant::now();
    let mut wait_error: Option<String> = None;
    drive_scripted_frames_players(game, frames, script, |game, frame_i, out, level_changed| {
        let last = frame_i + 1 == frames;
        game.sync_audio(&audio);
        // The script and the tick ran before this callback.
        let mut lap = shot_timing::Lap::start_at(frame_start);
        let mut timing = ShotFrameTimings { script_tick_secs: lap.lap(), ..ShotFrameTimings::default() };
        if level_changed {
            ensure_local_players(game, players);
        }
        // The game's render settings for this frame, from player 0's view and applied to every
        // view, each keeping its own output size (`--target-fps` acts only with
        // `AppOptions::headless_frame_timing`).
        let status = game.session().status;
        let frame_stats = clock.begin_frame(opts.initial_size, &mut views[0].0, status);
        let adjusted = game_render_config(game, views[0].0.config, &frame_stats);
        for (renderer, _) in &mut views {
            renderer.config = RenderConfig { output_size: renderer.config.output_size, ..adjusted };
            ensure_shading_ready(renderer, &ctx.device, downlevel);
        }
        sync_session_shading(game, &views[0].0);
        let sess = game.session();
        let mut enc = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("manifold-split-screen-shot") });
        clear_target(&mut enc, &target_view);
        let mut drawn = vec![false; views.len()];
        for (i, ((renderer, mesh_tex_rev), rect)) in views.iter_mut().zip(&rects).enumerate() {
            if level_changed {
                upload_session_assets(renderer, &ctx.device, &ctx.queue, sess);
            } else {
                upload_dirty_cells(renderer, &ctx.queue, sess, &out.dirty_cells);
            }
            sync_mesh_textures(renderer, &ctx.device, &ctx.queue, sess, mesh_tex_rev);
            sync_sky_assets(renderer, sess);
            timing.upload_secs += lap.lap();
            if i >= sess.player_count() {
                continue;
            }
            drawn[i] = true;
            let (meshes, sprites) = sess.build_visual_entities_for_view(i);
            let dyn_lights = sess.build_dynamic_lights();
            timing.visual_build_secs += lap.lap();
            if i == 0 {
                timing.frame_build = sess.assets.frame_build_stats();
            }
            timing.add_frame_build(sess.assets.frame_build_timings());
            // Only the last frame is kept: earlier ones draw no HUD (`hud: None` also stops the
            // renderer drawing the built-in HUD on the CPU).
            let ui_rgba = last.then(|| {
                let ui_ctx = sess.build_ui_context_for_player(i, Vec::new(), UiSettingsSnapshot::default(), None);
                ui.render_rgba(&ui_ctx, rect.w, rect.h)
            });
            if ui_rgba.is_some() {
                stats.hud_draws += 1;
                timing.hud_secs += lap.lap();
            }
            let overlay = ui_rgba.as_deref().filter(|_| renderer.config.debug_view == DebugView::None);
            let mut scene =
                frame_scene(sess, &meshes, &sprites, &dyn_lights, overlay, frame_i == 0 || level_changed, i);
            if !last {
                scene.hud = None;
            }
            renderer.render_frame_in_rect(&ctx.device, &ctx.queue, &mut enc, &target_view, rect.as_array(), &scene);
            sess.recycle_visual_entities(meshes);
            timing.encode_secs += lap.lap();
        }
        ctx.queue.submit([enc.finish()]);
        stats.frames += 1;
        // Wait for the GPU so the frame time includes its work.
        if let Err(e) = ctx.device.poll(wgpu::PollType::wait_indefinitely())
            && wait_error.is_none()
        {
            wait_error = Some(format!("waiting for the GPU failed: {e}"));
        }
        timing.gpu_wait_secs = lap.lap();
        // Only the views drawn this frame: a view without a player (a guest removed mid-shot)
        // rendered nothing, and its timer would hand back the last frame it did render.
        for ((renderer, _), _) in views.iter_mut().zip(&drawn).filter(|(_, drawn)| **drawn) {
            timing.gpu_passes.extend(renderer.wait_gpu_pass_ms(&ctx.device));
        }
        timing.render_size = views[0].0.render_size();
        stats.frame_timings.push(timing);
        if !last {
            // The last frame's time is taken after the read-back below.
            let wall_secs = frame_start.elapsed().as_secs_f32();
            stats.frame_secs.push(wall_secs);
            clock.end_frame(wall_secs);
            frame_start = Instant::now();
        }
    });
    if let Some(e) = wait_error {
        return Err(e);
    }
    stats.last_render_size = views[0].0.render_size();
    let readback_start = Instant::now();
    let rgba = read_back_rgba8(&ctx.device, &ctx.queue, &target, out_w, out_h)?;
    stats.readbacks += 1;
    if let Some(timing) = stats.frame_timings.last_mut() {
        timing.readback_secs = readback_start.elapsed().as_secs_f32();
    }
    stats.frame_secs.push(frame_start.elapsed().as_secs_f32());

    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| format!("failed creating '{}': {e}", parent.display()))?;
    }
    let (out_w, out_h, rgba) = downsample_shot(out_w, out_h, &rgba, supersample);
    let img = AtlasImage { width: out_w, height: out_h, rgba };
    std::fs::write(path, img.encode_png()?).map_err(|e| format!("failed writing '{}': {e}", path.display()))?;
    println!(
        "Saved headless split-screen screenshot ({}x{}, {} players, {} frames, med={:.1}ms p90={:.1}ms) on {} [{}] using {} -> {}",
        out_w,
        out_h,
        players,
        frames.max(1),
        stats.median_frame_secs() * 1000.0,
        stats.p90_frame_secs() * 1000.0,
        ctx.report.name,
        ctx.report.backend,
        views[0].0.active_upscaler().as_str(),
        path.display()
    );
    println!("{}", stats.timing_report());
    Ok(stats)
}

/// Clear `view` to black (the parts of a split-screen frame no view covers).
fn clear_target(enc: &mut wgpu::CommandEncoder, view: &wgpu::TextureView) {
    let _ = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("manifold-split-screen-clear"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
}

/// Read an RGBA8 texture of `w x h` back to the CPU (rows packed, top row first).
fn read_back_rgba8(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    tex: &wgpu::Texture,
    w: u32,
    h: u32,
) -> Result<Vec<u8>, String> {
    let row_bytes = (w * 4).div_ceil(256) * 256;
    let stage = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("manifold-split-screen-readback"),
        size: (row_bytes * h) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("manifold-split-screen-readback") });
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &stage,
            layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row_bytes), rows_per_image: Some(h) },
        },
        wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    );
    queue.submit([enc.finish()]);
    let slice = stage.slice(..);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| format!("waiting for the GPU failed: {e}"))?;
    let mapped = slice.get_mapped_range().map_err(|e| format!("could not read the rendered frame back: {e}"))?;
    let mut rgba = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        let off = (y * row_bytes) as usize;
        rgba.extend_from_slice(&mapped[off..off + (w * 4) as usize]);
    }
    drop(mapped);
    stage.unmap();
    Ok(rgba)
}

/// Remembers the game status from before a menu paused the game, so closing the menu restores
/// it instead of forcing `Playing` (a Game Over or Victory screen stays what it was).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MenuPause {
    saved: Option<GameStatus>,
}

impl MenuPause {
    /// A menu opened: remember `status` and pause the simulation if it was running.
    /// Opening a second menu on top of the first keeps the original status.
    pub fn enter(&mut self, status: &mut GameStatus) {
        if self.saved.is_none() {
            self.saved = Some(*status);
        }
        if *status == GameStatus::Playing {
            *status = GameStatus::Paused;
        }
    }

    /// All menus closed: put back the status from before the menu, unless the session changed
    /// it meanwhile (a level load or checkpoint restore made a new session).
    pub fn leave(&mut self, status: &mut GameStatus) {
        if let Some(prev) = self.saved.take()
            && *status == GameStatus::Paused
        {
            *status = prev;
        }
    }

    /// The session was replaced while a menu was open; its status is already right.
    pub fn forget(&mut self) {
        self.saved = None;
    }

    pub fn is_active(&self) -> bool {
        self.saved.is_some()
    }
}

/// Save a checkpoint while honouring any pause a menu put on a `Playing` session.
/// When `menu_open` is false (the Pause Menu action closed the menu before emitting
/// `SaveCheckpoint`), `menu_pause` is consumed so the game resumes in `Playing`. When `menu_open`
/// is true, any active menu pause is restored after saving.
fn save_checkpoint_through_menu(mgr: &mut LevelManager, menu_pause: &mut MenuPause, menu_open: bool) -> bool {
    if menu_open {
        let was_paused_by_menu = menu_pause.is_active();
        menu_pause.leave(&mut mgr.session_mut().status);
        let saved = mgr.save_checkpoint();
        if was_paused_by_menu {
            menu_pause.enter(&mut mgr.session_mut().status);
        }
        saved
    } else {
        menu_pause.leave(&mut mgr.session_mut().status);
        mgr.save_checkpoint()
    }
}

/// Clear held buttons and pending press edges for player 0 and every split-screen guest.
fn clear_all_inputs(primary: &mut InputState, guests: &mut [InputState]) {
    primary.clear();
    for guest in guests {
        guest.clear();
    }
}

/// Record a world-generation change as a pending temporal-history reset so an `Outdated` or
/// `Lost` surface acquisition before submission cannot drop the reset.
fn latch_level_switch(cur_gen: u64, uploaded_generation: &mut u64, pending_reset_history: &mut bool) -> bool {
    if cur_gen != *uploaded_generation {
        *uploaded_generation = cur_gen;
        *pending_reset_history = true;
        true
    } else {
        false
    }
}

struct GpuWindowState {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    surface_config: wgpu::SurfaceConfiguration,
    device: wgpu::Device,
    queue: wgpu::Queue,
    downlevel: wgpu::DownlevelFlags,
    renderer: Renderer,
    /// Split-screen: the renderer of each guest's view (player `i` at `i - 1`) and the mesh
    /// texture revision it has uploaded. Empty with one local player.
    guest_views: Vec<(Renderer, u64)>,
}

struct WindowRunner<G: ManifoldGame> {
    game: G,
    opts: AppOptions,
    gpu: Option<GpuWindowState>,
    startup_error: Option<String>,
    audio: AudioEngine,
    input_map: InputMap,
    input: InputState,
    gamepad: GamepadPoller,
    ui: UiController,
    menu_pause: MenuPause,
    uploaded_generation: u64,
    pending_reset_history: bool,
    uploaded_mesh_tex_rev: u64,
    mouse_delta: (f32, f32),
    cursor_pos: (f32, f32),
    scroll_delta: f32,
    cursor_captured: bool,
    show_minimap: bool,
    show_telemetry: bool,
    fps_smoothed: f32,
    /// FPS figure shown on the HUD, refreshed a few times a second so an idle HUD can be
    /// served from the overlay cache.
    fps_display: f32,
    fps_display_age: f32,
    last_tick: Instant,
    /// What sets the redraw rate (`redraw_policy`): the window has focus (true until the first
    /// focus event), is occluded (`WindowEvent::Occluded`), is minimized (resized to zero).
    focused: bool,
    occluded: bool,
    minimized: bool,
    /// When `about_to_wait` last asked for a redraw.
    last_redraw: Instant,
    /// Dynamic resolution (`--target-fps`): its controller (see `dynres::dynamic_resolution_step`).
    dynres: DynamicResolutionController,
    /// Refresh rate of the window's monitor in Hz (`None`: not known), read when the window is
    /// created, moved or rescaled: dynamic resolution never aims above it.
    refresh_hz: Option<f32>,
    /// Split-screen: button state of each guest's pad (player `i` at `i - 1`).
    guest_inputs: Vec<InputState>,
    /// Split-screen: HUD overlay cache of each guest's view (player `i` at `i - 1`).
    guest_uis: Vec<UiController>,
}

fn mouse_button_name(button: MouseButton) -> Option<&'static str> {
    match button {
        MouseButton::Left => Some("MouseLeft"),
        MouseButton::Right => Some("MouseRight"),
        MouseButton::Middle => Some("MouseMiddle"),
        MouseButton::Back => Some("MouseBack"),
        MouseButton::Forward => Some("MouseForward"),
        MouseButton::Other(_) => None,
    }
}

/// Where this frame's gamepad buttons go: menu navigation, dialogue navigation, or gameplay.
/// Buttons used by a menu or dialogue never also reach gameplay in the same frame (pressing A
/// on "Resume" must not also jump).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GamepadRoute {
    Menu,
    Dialogue,
    Gameplay,
}

/// Decide [`GamepadRoute`] from the UI state at the moment the pad was polled.
pub fn gamepad_route(menu_open: bool, dialogue_open: bool) -> GamepadRoute {
    if menu_open {
        GamepadRoute::Menu
    } else if dialogue_open {
        GamepadRoute::Dialogue
    } else {
        GamepadRoute::Gameplay
    }
}

/// Split-screen: whether pad `i`'s presses reach player `i`'s gameplay this frame, decided once
/// from the UI state at the moment the pads were read (a menu open, the owner of an open
/// conversation, pause pressed on any pad), before this frame's navigation runs. A press that
/// closes a menu or ends its player's conversation must not also act in the game.
fn split_pad_gameplay_edges(players: usize, menu_open: bool, dialogue_owner: Option<usize>, pause: bool) -> Vec<bool> {
    (0..players)
        .map(|i| !pause && gamepad_route(menu_open, dialogue_owner == Some(i)) == GamepadRoute::Gameplay)
        .collect()
}

/// How often the window redraws (see [`redraw_policy`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RedrawPolicy {
    /// Every event-loop pass (focused, visible).
    Continuous,
    /// A few times a second ([`THROTTLED_REDRAW_INTERVAL`]): visible but not focused.
    Throttled,
    /// Not at all: minimized or fully hidden.
    Paused,
}

/// Time between two redraws of a window that is visible but not focused (4 a second): the
/// pause menu stays drawn without keeping the GPU busy.
pub const THROTTLED_REDRAW_INTERVAL: std::time::Duration = std::time::Duration::from_millis(250);

/// Pure rule behind the window's redraw rate. A minimized (zero-size) or occluded window is not
/// drawn at all ([`RedrawPolicy::Paused`]); a visible window without focus is drawn every
/// [`THROTTLED_REDRAW_INTERVAL`] ([`RedrawPolicy::Throttled`]), and those frames do not run a
/// game that is still `Playing`; a focused one is drawn on every pass
/// ([`RedrawPolicy::Continuous`]).
///
/// winit 0.30 reports occlusion on macOS, X11 and the web only. On Windows and Wayland a window
/// covered by others but not minimized counts as visible, so without focus it is throttled, not
/// paused.
pub fn redraw_policy(focused: bool, occluded: bool, minimized: bool) -> RedrawPolicy {
    if minimized || occluded {
        RedrawPolicy::Paused
    } else if !focused {
        RedrawPolicy::Throttled
    } else {
        RedrawPolicy::Continuous
    }
}

/// What the window loop does before it sleeps under `policy`: whether to ask for a redraw now
/// (`last_redraw` is when the last one was asked for) and how long it may sleep. Throttled
/// windows sleep until the next redraw is due; paused ones until an event arrives.
fn redraw_schedule(policy: RedrawPolicy, last_redraw: Instant, now: Instant) -> (bool, ControlFlow) {
    match policy {
        RedrawPolicy::Continuous => (true, ControlFlow::Poll),
        RedrawPolicy::Throttled => {
            let due = now.saturating_duration_since(last_redraw) >= THROTTLED_REDRAW_INTERVAL;
            let from = if due { now } else { last_redraw };
            (due, ControlFlow::WaitUntil(from + THROTTLED_REDRAW_INTERVAL))
        }
        RedrawPolicy::Paused => (false, ControlFlow::Wait),
    }
}

/// The window loop's per-frame hand-off to the audio engine: the luminaire hum gain (the
/// session's `ambient_hum_gain()`, from `session.audio.ambient_hum`; applied on every frame,
/// stepped or not, also while paused) and, when the game stepped, the frame's sound cues and
/// threat level.
fn apply_frame_audio(audio: &AudioEngine, hum: f32, step_out: Option<&SessionStepOut>) {
    audio.set_ambient_hum(hum);
    if let Some(step_out) = step_out {
        audio.submit_frame(&step_out.sound_cues, hum, step_out.threat_level);
    }
}

/// Whether a frame drawn under `policy` runs the game. A throttled frame runs a paused or
/// finished session (the pause menu that focus loss opens) but not one that is still `Playing`
/// (focus was lost while a dialogue kept the menu shut), so the world does not go on in slow
/// motion in the background. Paused windows draw no frames.
fn frame_ticks_game(policy: RedrawPolicy, status: GameStatus) -> bool {
    match policy {
        RedrawPolicy::Continuous => true,
        RedrawPolicy::Throttled => status != GameStatus::Playing,
        RedrawPolicy::Paused => false,
    }
}

/// Frame timing of a window frame drawn at `now` under `policy`, with the frame clock last set
/// at `last_tick` and the smoothed frame rate `fps_smoothed`: this frame's `dt` (capped at
/// 0.1 s) and the smoothed frame rate after it. Only focused ([`RedrawPolicy::Continuous`])
/// frames feed the frame rate: background frames are slow on purpose, and the frame rate games
/// read (`FrameStats::fps`) and the HUD shows must not report them once focus is back.
fn frame_timing(policy: RedrawPolicy, last_tick: Instant, now: Instant, fps_smoothed: f32) -> (f32, f32) {
    let dt = now.saturating_duration_since(last_tick).as_secs_f32().min(0.1);
    let fps = if policy == RedrawPolicy::Continuous && dt > 1.0e-4 {
        fps_smoothed * 0.90 + (1.0 / dt) * 0.10
    } else {
        fps_smoothed
    };
    (dt, fps)
}

/// What a change of the window's redraw rate from `before` to `after` at `now` restarts: the
/// frame clock (`last_tick`), so the first frame at the new rate does not step the game by the
/// time spent at the old one (a minimized window draws no frames, background frames are 250 ms
/// apart), and dynamic resolution's interval (`dyn_timer`), so frames drawn at another rate never
/// decide a step.
fn restart_timing_on_policy_change(
    before: RedrawPolicy,
    after: RedrawPolicy,
    now: Instant,
    last_tick: &mut Instant,
    dyn_timer: &mut f32,
) {
    if after != before {
        *last_tick = now;
        *dyn_timer = 0.0;
    }
}

/// One player's [`PlayerInput`] from its binding state `st` (keys, mouse buttons and pad
/// buttons), its pad's sticks `gp`, the mouse movement `mouse` (already zero when the cursor is
/// not captured) and the wheel `scroll`.
fn player_input(
    map: &InputMap,
    st: &InputState,
    gp: &GamepadFrame,
    mouse: (f32, f32),
    scroll: f32,
    dt: f32,
) -> PlayerInput {
    let held = |a| st.action_held(map, a);
    let pressed = |a| st.action_pressed(map, a);

    let kb_fwd = (held(InputAction::MoveForward) as i32 - held(InputAction::MoveBackward) as i32) as f32;
    let kb_right = (held(InputAction::MoveRight) as i32 - held(InputAction::MoveLeft) as i32) as f32;

    let sens = map.mouse_sensitivity;
    let invert = if map.invert_y { -1.0 } else { 1.0 };
    let (mdx, mdy) = mouse;
    let zoom_d = scroll;

    let yaw_delta = mdx * sens + gp.look_yaw_rate * map.gamepad_look_speed * dt;
    let pitch_delta = (mdy * sens + gp.look_pitch_rate * map.gamepad_look_speed * dt) * invert;

    PlayerInput {
        move_forward: (kb_fwd + gp.move_forward).clamp(-1.0, 1.0),
        move_right: (kb_right + gp.move_right).clamp(-1.0, 1.0),
        look_yaw_delta: yaw_delta,
        look_pitch_delta: pitch_delta,
        sprint: held(InputAction::Sprint),
        crouch: held(InputAction::Crouch),
        jump: pressed(InputAction::Jump),
        jump_held: held(InputAction::Jump),
        fire: pressed(InputAction::PrimaryFire),
        fire_held: held(InputAction::PrimaryFire),
        throw_prop: pressed(InputAction::SecondaryThrow),
        toggle_flashlight: pressed(InputAction::Flashlight),
        toggle_view: pressed(InputAction::ToggleView),
        interact: pressed(InputAction::Interact),
        interact_held: held(InputAction::Interact),
        drop_marker: pressed(InputAction::DropMarker),
        zoom_delta: zoom_d * 0.15,
        abilities: std::array::from_fn(|i| InputAction::ABILITIES.get(i).is_some_and(|&a| pressed(a))),
        abilities_held: std::array::from_fn(|i| InputAction::ABILITIES.get(i).is_some_and(|&a| held(a))),
        aim_held: held(InputAction::Aim),
        triggers: gp.triggers,
        reload: pressed(InputAction::Reload),
        scroll: zoom_d,
    }
}

impl<G: ManifoldGame> WindowRunner<G> {
    fn new(mut game: G, opts: AppOptions) -> Self {
        start_local_players(&mut game, &opts);
        let assets_dirs = opts.resolved_assets_dirs();
        let audio = AudioEngine::start_with_asset_dirs(&assets_dirs);
        game.sync_audio(&audio);
        let uploaded_generation = game.world_generation();
        // Controls from the first folder of the search path that has them.
        let input_map = match assets_dirs.iter().map(|d| d.join("config/controls.toml")).find(|p| p.is_file()) {
            Some(path) => InputMap::load_or_default(&path),
            None => InputMap::default(),
        };
        let mut ui = UiController::new();
        ui.control_rows = input_map.control_rows();
        Self {
            game,
            opts,
            gpu: None,
            startup_error: None,
            audio,
            input_map,
            input: InputState::new(),
            gamepad: GamepadPoller::new(),
            ui,
            menu_pause: MenuPause::default(),
            uploaded_generation,
            pending_reset_history: false,
            uploaded_mesh_tex_rev: u64::MAX,
            mouse_delta: (0.0, 0.0),
            cursor_pos: (0.0, 0.0),
            scroll_delta: 0.0,
            cursor_captured: false,
            show_minimap: true,
            show_telemetry: true,
            fps_smoothed: 60.0,
            fps_display: 60.0,
            fps_display_age: 0.0,
            last_tick: Instant::now(),
            focused: true,
            occluded: false,
            minimized: false,
            last_redraw: Instant::now(),
            dynres: DynamicResolutionController::new(),
            refresh_hz: None,
            guest_inputs: Vec::new(),
            guest_uis: Vec::new(),
        }
    }

    fn fail_startup(&mut self, event_loop: &ActiveEventLoop, msg: String) {
        self.startup_error = Some(msg);
        event_loop.exit();
    }

    fn set_cursor_capture(&mut self, capture: bool) {
        self.cursor_captured = capture;
        if let Some(gpu) = &self.gpu {
            if capture {
                let _ = gpu
                    .window
                    .set_cursor_grab(CursorGrabMode::Locked)
                    .or_else(|_| gpu.window.set_cursor_grab(CursorGrabMode::Confined));
                gpu.window.set_cursor_visible(false);
            } else {
                let _ = gpu.window.set_cursor_grab(CursorGrabMode::None);
                gpu.window.set_cursor_visible(true);
            }
        }
    }

    fn key_matches_action(&self, code: KeyCode, action: InputAction) -> bool {
        let kn = format!("{code:?}");
        self.input_map.matches(action, |name| name == kn)
    }

    /// Call after anything outside [`tick_game`] that may have replaced the level.
    fn after_level_action(&mut self, gen_before: u64) {
        if self.game.world_generation() != gen_before {
            self.menu_pause.forget();
            self.game.on_level_loaded();
        }
    }

    fn build_ui_context(&self) -> UiRenderContext {
        self.build_ui_context_for(0)
    }

    /// The local player whose controls drive the UI right now: the owner of an open
    /// conversation (when no menu is open), otherwise player 0.
    fn ui_player(&self) -> usize {
        let sess = self.game.session();
        if !self.ui.is_menu_open() && sess.has_open_dialogue() && sess.dialogue_player < sess.player_count() {
            sess.dialogue_player
        } else {
            0
        }
    }

    /// The UI context (HUD, menus) of local player `player`'s view.
    fn build_ui_context_for(&self, player: usize) -> UiRenderContext {
        let levels = if let Some(mgr) = self.game.level_manager() {
            let cur_idx = mgr.current_index();
            mgr.levels()
                .iter()
                .enumerate()
                .map(|(i, l)| UiLevelItem {
                    id: l.id.clone(),
                    title: l.title.clone(),
                    mode_label: format!("{:?}", l.geometry_mode),
                    is_current: i == cur_idx,
                })
                .collect()
        } else {
            Vec::new()
        };

        let (bus_volumes, active_music) = self
            .audio
            .with_center(|ac| {
                let vols = [
                    ac.bus_volume(AudioBus::Master),
                    ac.bus_volume(AudioBus::Music),
                    ac.bus_volume(AudioBus::Ambience),
                    ac.bus_volume(AudioBus::Sfx),
                    ac.bus_volume(AudioBus::Ui),
                ];
                let tr = ac.inspect().active_music_track;
                (vols, tr)
            })
            .unwrap_or(([0.82, 0.62, 0.55, 0.88, 0.85], None));

        let post_label = format!("{:?}", self.game.session().post.profile);
        let settings = if let Some(gpu) = &self.gpu {
            UiSettingsSnapshot {
                bus_volumes,
                ray_quality_label: ray_quality_label(&gpu.renderer.config),
                upscaler_label: format!(
                    "{:?} ({})",
                    gpu.renderer.config.upscale_mode,
                    gpu.renderer.active_upscaler().as_str()
                ),
                preset_label: format!("{:?}", gpu.renderer.config.quality_preset),
                debug_view_label: format!("{:?}", gpu.renderer.config.debug_view),
                post_profile_label: post_label,
                show_minimap: self.show_minimap,
                show_telemetry: self.show_telemetry,
            }
        } else {
            UiSettingsSnapshot {
                bus_volumes,
                post_profile_label: post_label,
                show_minimap: self.show_minimap,
                show_telemetry: self.show_telemetry,
                ..UiSettingsSnapshot::default()
            }
        };

        let mut ctx = self.game.session().build_ui_context_for_player(player, levels, settings, active_music);
        ctx.fps = self.fps_display;
        // The HUD only shows whole seconds (or camcorder frames), so a finer clock would make
        // every frame look different to the overlay cache.
        ctx.elapsed_secs = if ctx.profile == PostProfile::RetroCamcorder {
            (ctx.elapsed_secs * 30.0).floor() / 30.0
        } else {
            ctx.elapsed_secs.floor()
        };
        ctx
    }

    /// Close every menu and put the game back the way it was before the menu opened.
    fn resume_from_menu(&mut self) {
        let status = &mut self.game.session_mut().status;
        self.menu_pause.leave(status);
        if !self.player_in_dialogue(0) {
            self.set_cursor_capture(true);
        }
    }

    fn execute_ui_command(&mut self, cmd: UiCommand, event_loop: &ActiveEventLoop) {
        let gen_before = self.game.world_generation();
        match cmd {
            UiCommand::Resume => {
                self.resume_from_menu();
            }
            UiCommand::SaveCheckpoint => {
                let menu_open = self.ui.is_menu_open();
                if !menu_open {
                    self.resume_from_menu();
                }
                if let Some(mgr) = self.game.level_manager_mut() {
                    if save_checkpoint_through_menu(mgr, &mut self.menu_pause, menu_open) {
                        mgr.session_mut().builtin_message("checkpoint_saved", &[], 2.2);
                        self.audio.play_ui("terminal_chime", 0.9);
                    } else {
                        mgr.session_mut().builtin_message("checkpoint_refused", &[], 2.2);
                    }
                } else {
                    self.game.session_mut().builtin_message("checkpoint_unavailable", &[], 2.2);
                }
            }
            UiCommand::RestoreCheckpoint => {
                if let Some(mgr) = self.game.level_manager_mut() {
                    let _ = mgr.restore_checkpoint();
                }
                self.after_level_action(gen_before);
                if !self.ui.is_menu_open() {
                    self.resume_from_menu();
                }
            }
            UiCommand::LoadLevel(id) => {
                if let Some(mgr) = self.game.level_manager_mut() {
                    let _ = mgr.load_level(&id);
                }
                self.after_level_action(gen_before);
                self.resume_from_menu();
            }
            UiCommand::NextLevel => {
                if let Some(mgr) = self.game.level_manager_mut() {
                    let _ = mgr.load_next_level();
                }
                self.after_level_action(gen_before);
                self.resume_from_menu();
            }
            UiCommand::SetBusVolume { bus, volume } => {
                self.audio.set_bus_volume(bus, volume);
            }
            UiCommand::CycleRayQuality => {
                if let Some(gpu) = &mut self.gpu {
                    // Off, Low, Medium, High, Ultra: the named tiers of `--quality`, so the
                    // middle tier's `near_field_gi` switch is set and cleared with it.
                    gpu.renderer.config.cycle_quality_name();
                }
                self.audio.play_ui("ui_click_confirm", 0.7);
            }
            UiCommand::CycleUpscaler => {
                if let Some(gpu) = &mut self.gpu {
                    gpu.renderer.config.upscale_mode = match gpu.renderer.config.upscale_mode {
                        UpscaleMode::Auto => UpscaleMode::TsrRcas,
                        UpscaleMode::TsrRcas => UpscaleMode::Bilinear,
                        _ => UpscaleMode::Auto,
                    };
                }
                self.audio.play_ui("ui_click_confirm", 0.7);
            }
            UiCommand::CyclePreset => {
                if let Some(gpu) = &mut self.gpu {
                    gpu.renderer.config.quality_preset = match gpu.renderer.config.quality_preset {
                        QualityPreset::NativeAA => QualityPreset::Quality,
                        QualityPreset::Quality => QualityPreset::Balanced,
                        QualityPreset::Balanced => QualityPreset::Performance,
                        _ => QualityPreset::NativeAA,
                    };
                }
                self.audio.play_ui("ui_click_confirm", 0.7);
            }
            UiCommand::CycleDebugView => {
                if let Some(gpu) = &mut self.gpu {
                    gpu.renderer.config.debug_view = match gpu.renderer.config.debug_view {
                        DebugView::None => DebugView::Normal,
                        DebugView::Normal => DebugView::DiffuseIrradiance,
                        DebugView::DiffuseIrradiance => DebugView::PortalSteps,
                        DebugView::PortalSteps => DebugView::MotionVectors,
                        _ => DebugView::None,
                    };
                }
                self.audio.play_ui("ui_click_confirm", 0.7);
            }
            UiCommand::CyclePostProfile => {
                let next = match self.game.session().post.profile {
                    PostProfile::CleanModern => PostProfile::CinematicFilmic,
                    PostProfile::CinematicFilmic => PostProfile::HighContrastSciFi,
                    PostProfile::HighContrastSciFi => PostProfile::RetroCamcorder,
                    PostProfile::RetroCamcorder => PostProfile::CleanModern,
                };
                self.game.session_mut().post.profile = next;
                self.audio.play_ui("ui_click_confirm", 0.7);
            }
            UiCommand::ToggleMinimap => {
                self.show_minimap = !self.show_minimap;
                self.audio.play_ui("ui_click_confirm", 0.65);
            }
            UiCommand::ToggleTelemetry => {
                self.show_telemetry = !self.show_telemetry;
                self.audio.play_ui("ui_click_confirm", 0.65);
            }
            UiCommand::SelectDialogueChoice(idx) => {
                let evs = self.game.session_mut().select_dialogue_choice(idx);
                self.game.on_tick(&evs, 0.0);
                self.after_level_action(gen_before);
                self.ui.dialogue_selected = 0;
                if !self.game.session().has_open_dialogue() && !self.ui.is_menu_open() {
                    self.set_cursor_capture(true);
                }
            }
            UiCommand::DismissDialogue => {
                self.game.session_mut().dismiss_dialogue();
                self.ui.dialogue_selected = 0;
                self.audio.play_ui("ui_back_whoosh", 0.6);
                if !self.ui.is_menu_open() {
                    self.set_cursor_capture(true);
                }
            }
            UiCommand::Quit => {
                event_loop.exit();
            }
        }
    }

    fn dispatch_ui_nav(&mut self, nav: UiNav, event_loop: &ActiveEventLoop) {
        let ctx = self.build_ui_context_for(self.ui_player());
        let cmd = self.ui.handle_nav(nav, &ctx);
        if self.ui.is_menu_open() {
            self.enter_menu();
        }
        if let Some(cmd) = cmd {
            self.execute_ui_command(cmd, event_loop);
        }
    }

    fn enter_menu(&mut self) {
        let status = &mut self.game.session_mut().status;
        self.menu_pause.enter(status);
        self.set_cursor_capture(false);
    }

    /// Run a hotkey action (checkpoints, level switching, hot reload, mute). Returns true if
    /// `action` is one of those.
    fn run_hotkey(&mut self, action: InputAction, event_loop: &ActiveEventLoop) -> bool {
        let gen_before = self.game.world_generation();
        match action {
            InputAction::QuickSave => self.execute_ui_command(UiCommand::SaveCheckpoint, event_loop),
            InputAction::QuickLoad => self.execute_ui_command(UiCommand::RestoreCheckpoint, event_loop),
            InputAction::NextLevel => {
                if let Some(mgr) = self.game.level_manager_mut() {
                    let _ = mgr.load_next_level();
                }
                self.after_level_action(gen_before);
            }
            InputAction::PrevLevel => {
                if let Some(mgr) = self.game.level_manager_mut() {
                    let _ = mgr.load_prev_level();
                }
                self.after_level_action(gen_before);
            }
            InputAction::HotReload => {
                if let Some(mgr) = self.game.level_manager_mut() {
                    let _ = mgr.reload_current_level();
                }
                self.after_level_action(gen_before);
            }
            InputAction::MuteMusic => {
                let muted = self
                    .audio
                    .with_center(|ac| {
                        let next = !ac.is_bus_muted(AudioBus::Music);
                        ac.set_bus_muted(AudioBus::Music, next);
                        next
                    })
                    .unwrap_or(false);
                self.game.session_mut().builtin_message(if muted { "music_muted" } else { "music_unmuted" }, &[], 2.0);
            }
            _ => return false,
        }
        true
    }

    const HOTKEYS: [InputAction; 6] = [
        InputAction::QuickSave,
        InputAction::QuickLoad,
        InputAction::NextLevel,
        InputAction::PrevLevel,
        InputAction::HotReload,
        InputAction::MuteMusic,
    ];

    fn build_input(&mut self, gp: GamepadFrame, dt: f32) -> PlayerInput {
        if self.ui.is_menu_open() || self.player_in_dialogue(0) {
            self.mouse_delta = (0.0, 0.0);
            self.scroll_delta = 0.0;
            self.input.end_frame();
            return PlayerInput::default();
        }
        let mouse = if self.cursor_captured { self.mouse_delta } else { (0.0, 0.0) };
        let input = player_input(&self.input_map, &self.input, &gp, mouse, self.scroll_delta, dt);
        self.mouse_delta = (0.0, 0.0);
        self.scroll_delta = 0.0;
        self.input.end_frame();
        input
    }

    /// The mouse position relative to the area player 0's UI is drawn in, and that area's
    /// size: the whole window, or player 0's view in split-screen while no menu is open.
    fn ui_pointer(&self) -> (f32, f32, u32, u32) {
        let (x, y) = self.cursor_pos;
        let Some(gpu) = self.gpu.as_ref() else {
            let (w, h) = self.opts.initial_size;
            return (x, y, w, h);
        };
        if self.opts.local_players <= 1 {
            let (w, h) = gpu.renderer.config.output_size;
            return (x, y, w, h);
        }
        let size = (gpu.surface_config.width, gpu.surface_config.height);
        if self.ui.is_menu_open() {
            return (x, y, size.0, size.1);
        }
        let r = split_screen_rects(self.opts.local_players, size, self.opts.split)[0];
        (x - r.x as f32, y - r.y as f32, r.w, r.h)
    }

    /// Whether local player `i` is in the open conversation (its controls drive the dialogue,
    /// not the game). Always player 0 in a single-player session.
    fn player_in_dialogue(&self, i: usize) -> bool {
        let sess = self.game.session();
        sess.has_open_dialogue() && sess.dialogue_player == i
    }

    /// Split-screen: route every pad (pause and menus from any pad, a conversation from its
    /// owner's controls, gameplay from each player's own pad slot) and build one input per
    /// player. Player 0 gets keyboard, mouse and pad 0; player `i > 0` gets pad `i` only.
    fn split_screen_inputs(
        &mut self,
        pads: &GamepadSnapshot,
        dt: f32,
        event_loop: &ActiveEventLoop,
    ) -> Vec<PlayerInput> {
        let n = self.opts.local_players.clamp(1, MAX_PLAYERS);
        self.guest_inputs.resize_with(n - 1, InputState::new);
        let frames: Vec<GamepadFrame> = (0..n).map(|i| pads.pad(i).copied().unwrap_or_default()).collect();
        let menu_open = self.ui.is_menu_open();
        let pause = self.input_map.matches(InputAction::Pause, |b| pads.merged.pressed(b));
        let sess = self.game.session();
        let dialogue_owner = sess.has_open_dialogue().then_some(sess.dialogue_player);
        // Decided once, before any navigation below can close a menu or a conversation.
        let edges = split_pad_gameplay_edges(n, menu_open, dialogue_owner, pause);
        for (i, frame) in frames.iter().enumerate() {
            match i {
                0 => self.input.set_gamepad(frame, edges[0]),
                _ => self.guest_inputs[i - 1].set_gamepad(frame, edges[i]),
            }
        }
        if pause {
            self.dispatch_ui_nav(UiNav::TogglePause, event_loop);
        } else if menu_open {
            self.handle_gamepad(&pads.merged, event_loop);
        } else if self.game.session().has_open_dialogue() {
            let owner = self.game.session().dialogue_player;
            if let Some(frame) = frames.get(owner) {
                let gp = *frame;
                self.handle_gamepad(&gp, event_loop);
            }
        } else {
            self.handle_gamepad(&frames[0], event_loop);
        }
        // `handle_gamepad` also fed player 0's state with the frame it routed; put pad 0 back,
        // with the decision made before the navigation (not the menu state it left behind).
        self.input.set_gamepad(&frames[0], edges[0]);

        let mut inputs = vec![self.build_input(frames[0], dt)];
        for (i, frame) in frames.iter().enumerate().skip(1) {
            let blocked = self.ui.is_menu_open() || self.player_in_dialogue(i);
            let st = &mut self.guest_inputs[i - 1];
            inputs.push(if blocked {
                PlayerInput::default()
            } else {
                player_input(&self.input_map, st, frame, (0.0, 0.0), 0.0, dt)
            });
            st.end_frame();
        }
        inputs
    }

    fn handle_key_press(&mut self, code: KeyCode, event_loop: &ActiveEventLoop) {
        let name = format!("{code:?}");
        let consumed = if self.key_matches_action(code, InputAction::Pause) {
            if self.ui.is_menu_open() {
                self.dispatch_ui_nav(UiNav::Back, event_loop);
            } else {
                self.dispatch_ui_nav(UiNav::TogglePause, event_loop);
            }
            true
        } else if code == KeyCode::Tab {
            self.dispatch_ui_nav(UiNav::ToggleCodex, event_loop);
            true
        } else if self.ui.is_menu_open() {
            let nav = match code {
                KeyCode::ArrowUp | KeyCode::KeyW => Some(UiNav::Up),
                KeyCode::ArrowDown | KeyCode::KeyS => Some(UiNav::Down),
                KeyCode::ArrowLeft | KeyCode::KeyA => Some(UiNav::Left),
                KeyCode::ArrowRight | KeyCode::KeyD => Some(UiNav::Right),
                KeyCode::Enter | KeyCode::Space => Some(UiNav::Confirm),
                KeyCode::Backspace => Some(UiNav::Back),
                _ => None,
            };
            if let Some(nav) = nav {
                self.dispatch_ui_nav(nav, event_loop);
            }
            true
        } else if self.player_in_dialogue(0) {
            let digit = match code {
                KeyCode::Digit1 => Some(0),
                KeyCode::Digit2 => Some(1),
                KeyCode::Digit3 => Some(2),
                KeyCode::Digit4 => Some(3),
                _ => None,
            };
            if let Some(idx) = digit {
                let ctx = self.build_ui_context();
                if let Some(cmd) = self.ui.handle_dialogue_key(idx, &ctx) {
                    self.execute_ui_command(cmd, event_loop);
                }
            } else {
                match code {
                    KeyCode::ArrowUp | KeyCode::KeyW => self.dispatch_ui_nav(UiNav::Up, event_loop),
                    KeyCode::ArrowDown | KeyCode::KeyS => self.dispatch_ui_nav(UiNav::Down, event_loop),
                    KeyCode::Enter | KeyCode::KeyE | KeyCode::Space => self.dispatch_ui_nav(UiNav::Confirm, event_loop),
                    _ => {}
                }
            }
            true
        } else if code == KeyCode::F11 {
            if let Some(gpu) = &self.gpu {
                let next = if gpu.window.fullscreen().is_some() { None } else { Some(Fullscreen::Borderless(None)) };
                gpu.window.set_fullscreen(next);
            }
            true
        } else if code == KeyCode::F1 {
            self.execute_ui_command(UiCommand::CycleDebugView, event_loop);
            true
        } else if code == KeyCode::F2 {
            self.execute_ui_command(UiCommand::CycleRayQuality, event_loop);
            true
        } else if code == KeyCode::F3 {
            self.execute_ui_command(UiCommand::CycleUpscaler, event_loop);
            true
        } else if code == KeyCode::F4 {
            self.execute_ui_command(UiCommand::CyclePreset, event_loop);
            true
        } else if let Some(action) = Self::HOTKEYS.into_iter().find(|&a| self.key_matches_action(code, a)) {
            self.run_hotkey(action, event_loop)
        } else {
            false
        };
        self.input.press(&name, !consumed);
    }

    fn handle_gamepad(&mut self, gp: &GamepadFrame, event_loop: &ActiveEventLoop) {
        let route = gamepad_route(self.ui.is_menu_open(), self.game.session().has_open_dialogue());
        let pause = self.input_map.matches(InputAction::Pause, |n| gp.pressed(n));
        // Pad presses used by a menu or dialogue never reach gameplay this frame.
        self.input.set_gamepad(gp, route == GamepadRoute::Gameplay && !pause);
        if pause {
            self.dispatch_ui_nav(UiNav::TogglePause, event_loop);
            return;
        }
        match route {
            GamepadRoute::Menu => {
                for (on, nav) in [
                    (gp.menu_up, UiNav::Up),
                    (gp.menu_down, UiNav::Down),
                    (gp.menu_left, UiNav::Left),
                    (gp.menu_right, UiNav::Right),
                    (gp.menu_confirm, UiNav::Confirm),
                    (gp.menu_back, UiNav::Back),
                ] {
                    if on && self.ui.is_menu_open() {
                        self.dispatch_ui_nav(nav, event_loop);
                    }
                }
            }
            GamepadRoute::Dialogue => {
                for (on, nav) in [
                    (gp.menu_up, UiNav::Up),
                    (gp.menu_down, UiNav::Down),
                    (gp.menu_confirm, UiNav::Confirm),
                    (gp.menu_back, UiNav::Back),
                ] {
                    if on && self.game.session().has_open_dialogue() {
                        self.dispatch_ui_nav(nav, event_loop);
                    }
                }
            }
            GamepadRoute::Gameplay => {
                for action in Self::HOTKEYS {
                    if self.input_map.matches(action, |n| gp.pressed(n)) {
                        self.run_hotkey(action, event_loop);
                    }
                }
            }
        }
    }

    /// This frame's renderer settings: dynamic resolution (`--target-fps`) writes
    /// `max_render_height`, then `ManifoldGame::adjust_render_config` sees the result and may
    /// change it (so a game that sets the cap every frame wins). Guest views copy player 0's
    /// settings when they are drawn. `dt` is this frame's duration.
    fn update_render_config(&mut self, dt: f32) {
        let Some(gpu) = &mut self.gpu else { return };
        let frame_stats = FrameStats {
            output_size: (gpu.surface_config.width, gpu.surface_config.height),
            render_size: gpu.renderer.render_size(),
            frame_secs: dt,
            fps: self.fps_smoothed,
            shading: gpu.renderer.active_shading(),
        };
        let can_step = !self.ui.is_menu_open()
            && self.game.session().status == GameStatus::Playing
            && gpu.renderer.render_cap_applies();
        if let Some(h) = dynres::dynamic_resolution_step(
            &mut self.dynres,
            &self.opts.dynamic_resolution,
            dt,
            self.opts.target_fps,
            self.refresh_hz,
            can_step,
            self.fps_smoothed,
            frame_stats.render_size.1,
            &gpu.renderer.config,
            self.opts.render_config.max_render_height,
        ) {
            gpu.renderer.config.max_render_height = h;
        }
        gpu.renderer.config = game_render_config(&mut self.game, gpu.renderer.config, &frame_stats);
        ensure_shading_ready(&mut gpu.renderer, &gpu.device, gpu.downlevel);
        sync_session_shading(&mut self.game, &gpu.renderer);
    }

    /// This window's redraw rate now.
    fn current_redraw_policy(&self) -> RedrawPolicy {
        redraw_policy(self.focused, self.occluded, self.minimized)
    }

    /// Records a focus, occlusion or size change. When it changes the redraw rate, the frame
    /// clock and dynamic resolution's interval restart (`restart_timing_on_policy_change`).
    fn set_window_state(&mut self, focused: bool, occluded: bool, minimized: bool) {
        let before = self.current_redraw_policy();
        (self.focused, self.occluded, self.minimized) = (focused, occluded, minimized);
        let after = self.current_redraw_policy();
        restart_timing_on_policy_change(before, after, Instant::now(), &mut self.last_tick, &mut self.dynres.timer);
    }
}

impl<G: ManifoldGame> ApplicationHandler for WindowRunner<G> {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.gpu.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title(self.game.title())
            // Logical pixels: the same apparent size on a high-DPI display.
            .with_inner_size(LogicalSize::new(self.opts.initial_size.0, self.opts.initial_size.1))
            .with_fullscreen(self.opts.fullscreen.then_some(Fullscreen::Borderless(None)));
        let window = match event_loop.create_window(attrs) {
            Ok(w) => Arc::new(w),
            Err(e) => return self.fail_startup(event_loop, format!("could not create a window: {e}")),
        };
        self.refresh_hz = monitor_refresh_hz(&window);

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: self.opts.backend.to_wgpu_backends(),
            flags: wgpu::InstanceFlags::default(),
            memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
            backend_options: wgpu::BackendOptions::default(),
            display: None,
        });
        let surface = match instance.create_surface(Arc::clone(&window)) {
            Ok(s) => s,
            Err(e) => {
                return self
                    .fail_startup(event_loop, format!("could not create a drawing surface for the window: {e}"));
            }
        };
        // Hardware GPUs only: a software adapter needs minutes per frame (see `SoftwareGpuPolicy`).
        let adapter = match manifold_render::request_adapter(&instance, Some(&surface)) {
            Ok(a) => a,
            Err(e) => {
                return self.fail_startup(
                    event_loop,
                    format!(
                        "no GPU adapter can draw to this window with backend {:?} ({e}); check the graphics driver or try --backend vulkan|dx12|metal",
                        self.opts.backend
                    ),
                );
            }
        };
        let info = adapter.get_info();
        let limits = manifold_render::required_limits(&adapter);
        let (device, queue) = match pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("manifold-window-device"),
            required_features: manifold_render::required_features(&adapter),
            required_limits: limits,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        })) {
            Ok(dq) => dq,
            Err(e) => {
                return self.fail_startup(
                    event_loop,
                    format!("could not open GPU device '{}' ({:?}): {e}", info.name, info.backend),
                );
            }
        };

        let phys = window.inner_size();
        let w = phys.width.max(1);
        let h = phys.height.max(1);
        let Some(mut surface_config) = surface.get_default_config(&adapter, w, h) else {
            return self.fail_startup(
                event_loop,
                format!("GPU '{}' cannot present to this window (no supported surface format)", info.name),
            );
        };
        surface_config.present_mode = wgpu::PresentMode::AutoVsync;
        surface.configure(&device, &surface_config);

        let downlevel = adapter.get_downlevel_capabilities().flags;
        let mut rcfg = self.opts.render_config;
        rcfg.output_size = (w, h);
        let mut renderer = Renderer::new(&device, &queue, &info, surface_config.format, rcfg);
        // A window never waits for the physical sky: a moving sun rebuilds it on a worker thread
        // (headless shots and playtests keep the blocking, deterministic default).
        renderer.set_sky_update(manifold_render::SkyUpdate::Background);
        ensure_shading_ready(&mut renderer, &device, downlevel);
        sync_session_shading(&mut self.game, &renderer);
        upload_session_assets(&mut renderer, &device, &queue, self.game.session());
        self.uploaded_generation = self.game.world_generation();
        self.uploaded_mesh_tex_rev = self.game.session().assets.mesh_textures_revision();
        // Split-screen: one more renderer (own history and render size) per guest view; the
        // views are laid out every frame from the window size.
        let guest_views = (1..self.opts.local_players.clamp(1, MAX_PLAYERS))
            .map(|_| {
                let mut r = Renderer::new(&device, &queue, &info, surface_config.format, rcfg);
                r.set_sky_update(manifold_render::SkyUpdate::Background);
                ensure_shading_ready(&mut r, &device, downlevel);
                upload_session_assets(&mut r, &device, &queue, self.game.session());
                (r, self.uploaded_mesh_tex_rev)
            })
            .collect();

        self.gpu =
            Some(GpuWindowState { window, surface, surface_config, device, queue, downlevel, renderer, guest_views });
        self.set_cursor_capture(true);
        self.last_tick = Instant::now();
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _window_id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Focused(true) => self.set_window_state(true, self.occluded, self.minimized),
            WindowEvent::Occluded(occluded) => self.set_window_state(self.focused, occluded, self.minimized),
            // Possibly another monitor: dynamic resolution aims at most at its refresh rate.
            WindowEvent::Moved(_) | WindowEvent::ScaleFactorChanged { .. } => {
                if let Some(gpu) = &self.gpu {
                    self.refresh_hz = monitor_refresh_hz(&gpu.window);
                }
            }
            WindowEvent::Focused(false) => {
                // Redraw a few times a second from now on (`redraw_policy`).
                self.set_window_state(false, self.occluded, self.minimized);
                // Forget held keys and pending presses, and pause a running game so nothing
                // happens to the player while the window is in the background.
                clear_all_inputs(&mut self.input, &mut self.guest_inputs);
                self.mouse_delta = (0.0, 0.0);
                self.scroll_delta = 0.0;
                self.ui.handle_pointer_up();
                if !self.ui.is_menu_open()
                    && !self.game.session().has_open_dialogue()
                    && self.game.session().status == GameStatus::Playing
                {
                    self.ui.open_pause();
                    self.enter_menu();
                }
                self.set_cursor_capture(false);
            }
            WindowEvent::CursorMoved { position, .. } => {
                self.cursor_pos = (position.x as f32, position.y as f32);
                if self.ui.is_menu_open() || self.player_in_dialogue(0) {
                    let (px, py, w, h) = self.ui_pointer();
                    let ctx = self.build_ui_context();
                    if let Some(cmd) = self.ui.handle_pointer_move(px, py, w, h, &ctx) {
                        self.execute_ui_command(cmd, event_loop);
                    }
                }
            }
            WindowEvent::MouseInput { state: ElementState::Released, button, .. } => {
                if button == MouseButton::Left {
                    self.ui.handle_pointer_up();
                }
                if let Some(name) = mouse_button_name(button) {
                    self.input.release(name);
                }
            }
            WindowEvent::MouseInput { state: ElementState::Pressed, button, .. } => {
                if self.ui.is_menu_open() || self.player_in_dialogue(0) {
                    if button == MouseButton::Left {
                        let (px, py, w, h) = self.ui_pointer();
                        let ctx = self.build_ui_context();
                        let cmd = self.ui.handle_pointer_down(px, py, w, h, &ctx);
                        if self.ui.is_menu_open() {
                            self.enter_menu();
                        }
                        if let Some(cmd) = cmd {
                            self.execute_ui_command(cmd, event_loop);
                        }
                    }
                } else if !self.cursor_captured {
                    // This click only grabs the mouse; it is not a game press.
                    self.set_cursor_capture(true);
                } else if let Some(name) = mouse_button_name(button) {
                    self.input.press(name, true);
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let y = match delta {
                    MouseScrollDelta::LineDelta(_, ly) => ly,
                    MouseScrollDelta::PixelDelta(pos) => (pos.y as f32) / 40.0,
                };
                if self.ui.is_menu_open() {
                    // Scroll the Codex and Level Manager lists instead of zooming.
                    let ctx = self.build_ui_context();
                    self.ui.handle_scroll(y, &ctx);
                } else {
                    self.scroll_delta += y;
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(code) = event.physical_key {
                    if event.state == ElementState::Pressed {
                        if !event.repeat {
                            self.handle_key_press(code, event_loop);
                        }
                    } else {
                        self.input.release(&format!("{code:?}"));
                    }
                }
            }
            WindowEvent::Resized(new_size) => {
                // A zero size is how Windows reports a minimized window: stop drawing.
                let minimized = new_size.width == 0 || new_size.height == 0;
                self.set_window_state(self.focused, self.occluded, minimized);
                if let Some(gpu) = &mut self.gpu
                    && new_size.width > 0
                    && new_size.height > 0
                {
                    gpu.surface_config.width = new_size.width;
                    gpu.surface_config.height = new_size.height;
                    gpu.surface.configure(&gpu.device, &gpu.surface_config);
                    gpu.renderer.config.output_size = (new_size.width, new_size.height);
                }
            }
            WindowEvent::RedrawRequested => {
                let policy = self.current_redraw_policy();
                if policy == RedrawPolicy::Paused {
                    // Minimized or hidden: draw nothing, and restart the frame clock so the first
                    // frame back does not count the time away.
                    self.last_tick = Instant::now();
                    return;
                }
                let now = Instant::now();
                let dt;
                (dt, self.fps_smoothed) = frame_timing(policy, self.last_tick, now, self.fps_smoothed);
                self.last_tick = now;
                self.fps_display_age += dt;
                if self.fps_display_age >= 0.25 {
                    self.fps_display_age = 0.0;
                    self.fps_display = self.fps_smoothed.round();
                }
                if self.player_in_dialogue(0) && self.cursor_captured {
                    self.set_cursor_capture(false);
                }

                let pads =
                    self.gamepad.poll_pads(self.input_map.gamepad_deadzone, self.input_map.gamepad_trigger_threshold);
                let split = self.opts.local_players > 1;
                let inputs = if split {
                    self.split_screen_inputs(&pads, dt, event_loop)
                } else {
                    let gp = pads.merged;
                    self.handle_gamepad(&gp, event_loop);
                    vec![self.build_input(gp, dt)]
                };
                // A background frame only redraws a game that is still playing (`frame_ticks_game`).
                let step_out = frame_ticks_game(policy, self.game.session().status)
                    .then(|| tick_game_players(&mut self.game, &inputs, dt));
                self.game.sync_audio(&self.audio);
                // Dynamic resolution and the game's settings hook see focused frames only: 4 Hz
                // background frames would read as slow and shrink the traced height.
                if policy == RedrawPolicy::Continuous {
                    self.update_render_config(dt);
                }
                if split && self.game.world_generation() != self.uploaded_generation {
                    // A new session (level load, checkpoint): bring the guests back.
                    ensure_local_players(&mut self.game, self.opts.local_players);
                }

                // The luminaire hum is the session's choice (`session.audio.ambient_hum`, off by
                // default), applied on every frame, stepped or not.
                apply_frame_audio(&self.audio, self.game.session().ambient_hum_gain(), step_out.as_ref());
                let dirty_cells = step_out.as_ref().map_or(&[][..], |s| s.dirty_cells.as_slice());

                let ui_ctx = self.build_ui_context();
                // Split-screen HUDs of the guests (the menus are drawn full-window by view 0).
                let guest_ctxs: Vec<UiRenderContext> = if split && !self.ui.is_menu_open() {
                    (1..self.game.session().player_count().min(self.opts.local_players))
                        .map(|i| self.build_ui_context_for(i))
                        .collect()
                } else {
                    Vec::new()
                };
                let Some(gpu) = &mut self.gpu else { return };

                let cur_gen = self.game.world_generation();
                if latch_level_switch(cur_gen, &mut self.uploaded_generation, &mut self.pending_reset_history) {
                    gpu.window.set_title(self.game.title());
                    upload_session_assets(&mut gpu.renderer, &gpu.device, &gpu.queue, self.game.session());
                    for (r, _) in &mut gpu.guest_views {
                        upload_session_assets(r, &gpu.device, &gpu.queue, self.game.session());
                    }
                } else {
                    upload_dirty_cells(&mut gpu.renderer, &gpu.queue, self.game.session(), dirty_cells);
                    for (r, _) in &mut gpu.guest_views {
                        upload_dirty_cells(r, &gpu.queue, self.game.session(), dirty_cells);
                    }
                }
                sync_mesh_textures(
                    &mut gpu.renderer,
                    &gpu.device,
                    &gpu.queue,
                    self.game.session(),
                    &mut self.uploaded_mesh_tex_rev,
                );
                sync_sky_assets(&mut gpu.renderer, self.game.session());
                for (r, rev) in &mut gpu.guest_views {
                    sync_mesh_textures(r, &gpu.device, &gpu.queue, self.game.session(), rev);
                    sync_sky_assets(r, self.game.session());
                }

                let frame = match gpu.surface.get_current_texture() {
                    wgpu::CurrentSurfaceTexture::Success(tex) => tex,
                    wgpu::CurrentSurfaceTexture::Suboptimal(tex) => tex,
                    wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                        gpu.surface.configure(&gpu.device, &gpu.surface_config);
                        return;
                    }
                    _ => return,
                };

                let view = frame.texture.create_view(&wgpu::TextureViewDescriptor::default());
                let mut enc = gpu
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("manifold-window-frame") });
                let reset_history = self.pending_reset_history;

                if split {
                    let sess = self.game.session();
                    let size = (gpu.surface_config.width, gpu.surface_config.height);
                    let menu_open = self.ui.is_menu_open();
                    // Menus and the pause screen are full-window over player 0's view.
                    let rects = if menu_open {
                        split_screen_rects(1, size, self.opts.split)
                    } else {
                        split_screen_rects(self.opts.local_players, size, self.opts.split)
                    };
                    let dyn_lights = sess.build_dynamic_lights();
                    let base_cfg = gpu.renderer.config;
                    clear_target(&mut enc, &view);
                    self.guest_uis.resize_with(gpu.guest_views.len(), UiController::new);
                    for (i, rect) in rects.iter().enumerate() {
                        if i >= sess.player_count() {
                            continue;
                        }
                        let (meshes, sprites) = sess.build_visual_entities_for_view(i);
                        let (renderer, ui) = if i == 0 {
                            let _ = self.ui.render_rgba_cached(&ui_ctx, rect.w, rect.h);
                            (&mut gpu.renderer, &self.ui)
                        } else {
                            let Some((r, _)) = gpu.guest_views.get_mut(i - 1) else { continue };
                            let Some(ctx) = guest_ctxs.get(i - 1) else { continue };
                            // Guests follow the settings menu (quality, upscaler, debug view).
                            r.config = base_cfg;
                            ensure_shading_ready(r, &gpu.device, gpu.downlevel);
                            let gui = &mut self.guest_uis[i - 1];
                            gui.dialogue_selected = self.ui.dialogue_selected;
                            let _ = gui.render_rgba_cached(ctx, rect.w, rect.h);
                            (r, &*gui)
                        };
                        renderer.config.output_size = (rect.w, rect.h);
                        let show_ui = renderer.config.debug_view == DebugView::None || menu_open;
                        let mut scene = frame_scene(
                            sess,
                            &meshes,
                            &sprites,
                            &dyn_lights,
                            if show_ui { ui.cached_overlay() } else { None },
                            reset_history,
                            i,
                        );
                        if show_ui {
                            // Upload only what changed since the overlay this renderer holds.
                            scene.hud_overlay_revision = Some(ui.overlay_revision());
                            scene.hud_overlay_dirty = ui.overlay_dirty_rects();
                        }
                        renderer.render_frame_in_rect(
                            &gpu.device,
                            &gpu.queue,
                            &mut enc,
                            &view,
                            rect.as_array(),
                            &scene,
                        );
                        sess.recycle_visual_entities(meshes);
                    }
                } else {
                    let sess = self.game.session();
                    let (meshes, sprites) = sess.build_visual_entities();
                    let dyn_lights = sess.build_dynamic_lights();
                    let out_sz = gpu.renderer.config.output_size;
                    let show_ui = gpu.renderer.config.debug_view == DebugView::None || self.ui.is_menu_open();
                    let _ = self.ui.render_rgba_cached(&ui_ctx, out_sz.0, out_sz.1);
                    let mut scene = frame_scene(
                        sess,
                        &meshes,
                        &sprites,
                        &dyn_lights,
                        if show_ui { self.ui.cached_overlay() } else { None },
                        reset_history,
                        0,
                    );
                    if show_ui {
                        // Upload only what changed since the overlay the renderer holds.
                        scene.hud_overlay_revision = Some(self.ui.overlay_revision());
                        scene.hud_overlay_dirty = self.ui.overlay_dirty_rects();
                    }
                    gpu.renderer.render_frame(&gpu.device, &gpu.queue, &mut enc, &view, &scene);
                    sess.recycle_visual_entities(meshes);
                }

                gpu.queue.submit([enc.finish()]);
                self.pending_reset_history = false;
                gpu.queue.present(frame);
            }
            _ => {}
        }
    }

    fn device_event(&mut self, _event_loop: &ActiveEventLoop, _device_id: DeviceId, event: DeviceEvent) {
        if let DeviceEvent::MouseMotion { delta: (dx, dy) } = event
            && self.cursor_captured
            && !self.ui.is_menu_open()
        {
            self.mouse_delta.0 += dx as f32;
            self.mouse_delta.1 += dy as f32;
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        let Some(gpu) = &self.gpu else { return };
        // Full speed with focus, a few frames a second without, none while minimized or hidden.
        let now = Instant::now();
        let (redraw, flow) = redraw_schedule(self.current_redraw_policy(), self.last_redraw, now);
        if redraw {
            gpu.window.request_redraw();
            self.last_redraw = now;
        }
        event_loop.set_control_flow(flow);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use manifold_render::RayQuality;

    #[test]
    fn menus_do_not_overwrite_game_over_or_victory() {
        for start in [GameStatus::GameOver, GameStatus::Victory] {
            let mut status = start;
            let mut pause = MenuPause::default();
            pause.enter(&mut status); // Esc opens the pause menu
            assert_eq!(status, start, "opening a menu keeps {start:?}");
            pause.enter(&mut status); // a submenu
            pause.leave(&mut status); // Esc closes it
            assert_eq!(status, start, "closing the menu keeps {start:?}");
        }
        let mut status = GameStatus::Playing;
        let mut pause = MenuPause::default();
        pause.enter(&mut status);
        assert_eq!(status, GameStatus::Paused);
        pause.leave(&mut status);
        assert_eq!(status, GameStatus::Playing);
        // A new session (level load) while paused keeps its own status.
        pause.enter(&mut status);
        let mut new_session_status = GameStatus::Playing;
        pause.forget();
        pause.leave(&mut new_session_status);
        assert_eq!(new_session_status, GameStatus::Playing);
    }

    #[test]
    fn gamepad_presses_used_by_menus_and_dialogue_do_not_reach_gameplay() {
        assert_eq!(gamepad_route(true, false), GamepadRoute::Menu);
        assert_eq!(gamepad_route(true, true), GamepadRoute::Menu);
        assert_eq!(gamepad_route(false, true), GamepadRoute::Dialogue);
        assert_eq!(gamepad_route(false, false), GamepadRoute::Gameplay);
    }

    #[test]
    fn split_screen_pad_presses_follow_the_ui_state_from_before_the_frames_navigation() {
        // A menu was open when the pads were read: no pad's press reaches gameplay, also not
        // pad 0's after its "A on Resume" closed the menu.
        assert_eq!(split_pad_gameplay_edges(2, true, None, false), vec![false, false]);
        // Player 0 was in a conversation: its pad drives the dialogue only, even when the
        // press ended the conversation; the guest's pad plays.
        assert_eq!(split_pad_gameplay_edges(2, false, Some(0), false), vec![false, true]);
        assert_eq!(split_pad_gameplay_edges(3, false, Some(2), false), vec![true, true, false]);
        // Pause pressed on any pad: nobody's press reaches gameplay this frame.
        assert_eq!(split_pad_gameplay_edges(2, false, None, true), vec![false, false]);
        assert_eq!(split_pad_gameplay_edges(4, false, None, false), vec![true; 4]);
    }

    #[test]
    fn app_options_parse_assets_and_reject_bad_values() {
        let args: Vec<String> =
            ["--assets", "x/assets", "--size", "0x0", "--quality", "ultra"].iter().map(|s| s.to_string()).collect();
        let o = AppOptions::from_args(&args);
        assert_eq!(o.assets_dir.as_deref(), Some(Path::new("x/assets")));
        assert_eq!(o.initial_size, (1280, 720), "0x0 is rejected");
        assert_eq!(o.render_config.quality, RayQuality::Ultra);
        assert!(!o.fullscreen, "windowed unless asked");
    }

    #[test]
    fn fullscreen_and_windowed_flags_last_one_wins() {
        let parse = |a: &[&str]| AppOptions::from_args(&a.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        assert!(parse(&["--fullscreen"]).fullscreen);
        assert!(!parse(&["--fullscreen", "--windowed"]).fullscreen);
        assert!(parse(&["--windowed", "--size", "800x600", "--fullscreen"]).fullscreen);
        // The flag takes no value: what follows it is still parsed.
        let o = parse(&["--fullscreen", "--quality", "low"]);
        assert!(o.fullscreen);
        assert_eq!(o.render_config.quality, RayQuality::Low);
    }

    #[test]
    fn players_and_split_flags_parse_and_reject_bad_values() {
        let parse = |a: &[&str]| AppOptions::from_args(&a.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        let o = parse(&[]);
        assert_eq!((o.local_players, o.split), (1, SplitDirection::Horizontal), "one player, top/bottom");
        let o = parse(&["--players", "2", "--split", "vertical", "--quality", "low"]);
        assert_eq!((o.local_players, o.split), (2, SplitDirection::Vertical));
        assert_eq!(o.render_config.quality, RayQuality::Low, "later flags still parse");
        assert_eq!(parse(&["--players", "4", "--split", "H"]).split, SplitDirection::Horizontal);
        assert_eq!(parse(&["--players", "4"]).local_players, MAX_PLAYERS);
        for bad in ["0", "5", "two", "-1"] {
            assert_eq!(parse(&["--players", bad]).local_players, 1, "--players {bad} is refused");
        }
        let o = parse(&["--players", "3", "--split", "diagonal"]);
        assert_eq!((o.local_players, o.split), (3, SplitDirection::Horizontal), "a bad --split keeps the default");
    }

    /// Every pixel of the window is in exactly one view (as many views as players, up to 4).
    fn assert_tiles(rects: &[ViewRect], size: (u32, u32), covered_views: usize) {
        let mut hits = vec![0u8; (size.0 * size.1) as usize];
        for r in rects {
            assert!(r.x + r.w <= size.0 && r.y + r.h <= size.1, "{r:?} inside {size:?}");
            for y in r.y..r.y + r.h {
                for x in r.x..r.x + r.w {
                    hits[(y * size.0 + x) as usize] += 1;
                }
            }
        }
        assert!(hits.iter().all(|&h| h <= 1), "views overlap in {size:?}: {rects:?}");
        if covered_views == rects.len() && rects.len() != 3 {
            assert!(hits.iter().all(|&h| h == 1), "views leave gaps in {size:?}: {rects:?}");
        }
    }

    #[test]
    fn split_screen_layouts_tile_the_window_including_odd_sizes() {
        let r = |x, y, w, h| ViewRect { x, y, w, h };
        let h = SplitDirection::Horizontal;
        let v = SplitDirection::Vertical;
        assert_eq!(split_screen_rects(1, (1280, 720), h), [r(0, 0, 1280, 720)]);
        assert_eq!(split_screen_rects(2, (1280, 720), h), [r(0, 0, 1280, 360), r(0, 360, 1280, 360)]);
        assert_eq!(split_screen_rects(2, (1280, 720), v), [r(0, 0, 640, 720), r(640, 0, 640, 720)]);
        // Odd sizes: the extra pixel goes to the lower / right view.
        assert_eq!(split_screen_rects(2, (1281, 721), h), [r(0, 0, 1281, 360), r(0, 360, 1281, 361)]);
        assert_eq!(split_screen_rects(2, (1281, 721), v), [r(0, 0, 640, 721), r(640, 0, 641, 721)]);
        assert_eq!(
            split_screen_rects(4, (1281, 721), h),
            [
                r(0, 0, 640, 360),
                r(640, 0, 641, 360),
                r(0, 360, 640, 361),
                r(640, 360, 641, 361)
            ]
        );
        // Three players: three quadrants in reading order, the fourth stays empty; the split
        // direction only matters for two.
        let three = split_screen_rects(3, (801, 601), v);
        assert_eq!(three, split_screen_rects(4, (801, 601), h)[..3]);
        // Out-of-range counts are clamped.
        assert_eq!(split_screen_rects(0, (640, 480), h).len(), 1);
        assert_eq!(split_screen_rects(9, (640, 480), h).len(), MAX_PLAYERS);
        for size in [(1280, 720), (1281, 721), (7, 5), (2, 2), (3, 2)] {
            for n in 1..=MAX_PLAYERS {
                for split in [h, v] {
                    let rects = split_screen_rects(n, size, split);
                    assert_eq!(rects.len(), n);
                    assert_tiles(&rects, size, n);
                }
            }
        }
        // Too small to split: every view is still at least 1x1 and inside the window.
        for r in split_screen_rects(4, (1, 1), h) {
            assert_eq!(r, ViewRect { x: 0, y: 0, w: 1, h: 1 });
        }
        for r in split_screen_rects(2, (3, 1), h) {
            assert!(r.w >= 1 && r.h >= 1 && r.x + r.w <= 3 && r.y + r.h <= 1, "{r:?}");
        }
    }

    #[test]
    fn assets_dir_search_order() {
        let root = std::env::temp_dir().join(format!("manifold_app_assets_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let exe_dir = root.join("game/target/release");
        std::fs::create_dir_all(&exe_dir).unwrap();
        std::fs::create_dir_all(root.join("game/assets")).unwrap();
        let cwd = root.join("elsewhere");
        std::fs::create_dir_all(&cwd).unwrap();
        let exe = exe_dir.join("game.exe");

        // Not in the working directory: found by walking up from the executable.
        let (dir, src) = find_assets_dir(None, None, &cwd, Some(&exe)).unwrap();
        assert_eq!((dir, src), (root.join("game/assets"), AssetsDirSource::NearExecutable));
        // The working directory wins over the executable.
        std::fs::create_dir_all(cwd.join("assets")).unwrap();
        let (_, src) = find_assets_dir(None, None, &cwd, Some(&exe)).unwrap();
        assert_eq!(src, AssetsDirSource::WorkingDir);
        // The environment variable wins over the working directory.
        let env_dir = root.join("env_assets");
        std::fs::create_dir_all(&env_dir).unwrap();
        let (_, src) = find_assets_dir(None, Some(&env_dir), &cwd, Some(&exe)).unwrap();
        assert_eq!(src, AssetsDirSource::Env);
        // An explicit folder wins over everything; a missing one finds nothing.
        let (_, src) = find_assets_dir(Some(&env_dir), None, &cwd, Some(&exe)).unwrap();
        assert_eq!(src, AssetsDirSource::Explicit);
        assert!(find_assets_dir(Some(&root.join("nope")), None, &cwd, Some(&exe)).is_none());
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Issue 66: what the window loop does under each redraw policy (`redraw_schedule` in
    /// `about_to_wait`, `frame_ticks_game` in `RedrawRequested`); the loop itself needs a window.
    #[test]
    fn issue_66_redraw_schedule_and_ticking() {
        let t0 = Instant::now();
        let ms = std::time::Duration::from_millis;

        // Focused: redraw on every pass, never sleep.
        assert_eq!(redraw_schedule(RedrawPolicy::Continuous, t0, t0), (true, ControlFlow::Poll));
        assert_eq!(redraw_schedule(RedrawPolicy::Continuous, t0, t0 + ms(1)), (true, ControlFlow::Poll));

        // Background: no redraw before the interval has passed since the last one; the loop
        // sleeps until it is due. Once due, redraw and sleep one more interval from now.
        let i = THROTTLED_REDRAW_INTERVAL;
        assert_eq!(redraw_schedule(RedrawPolicy::Throttled, t0, t0 + ms(10)), (false, ControlFlow::WaitUntil(t0 + i)));
        assert_eq!(redraw_schedule(RedrawPolicy::Throttled, t0, t0 + i), (true, ControlFlow::WaitUntil(t0 + i + i)));
        let late = t0 + i + ms(40);
        assert_eq!(redraw_schedule(RedrawPolicy::Throttled, t0, late), (true, ControlFlow::WaitUntil(late + i)));
        // A last redraw stamped after `now` (clock read earlier) is not due and does not panic.
        assert_eq!(
            redraw_schedule(RedrawPolicy::Throttled, t0 + ms(5), t0),
            (false, ControlFlow::WaitUntil(t0 + ms(5) + i))
        );

        // Minimized or hidden: no redraw, sleep until an event.
        assert_eq!(redraw_schedule(RedrawPolicy::Paused, t0, t0 + ms(10_000)), (false, ControlFlow::Wait));

        // Which frames run the game: every focused frame; a background frame only when the
        // session is not playing (the pause menu that focus loss opens), so a game left playing
        // (a dialogue kept the menu shut) does not run in slow motion; no frame while paused.
        for status in [
            GameStatus::Title,
            GameStatus::Playing,
            GameStatus::Paused,
            GameStatus::GameOver,
            GameStatus::Victory,
        ] {
            assert!(frame_ticks_game(RedrawPolicy::Continuous, status), "{status:?}");
            assert_eq!(frame_ticks_game(RedrawPolicy::Throttled, status), status != GameStatus::Playing, "{status:?}");
            assert!(!frame_ticks_game(RedrawPolicy::Paused, status), "{status:?}");
        }
    }

    /// Issue 66: frame timing across a stretch in the background (`frame_timing` in
    /// `RedrawRequested`, `restart_timing_on_policy_change` in `set_window_state`). The first
    /// focused frame steps the game by its own duration, not by the time since the last
    /// background frame, and the frame rate games read (`FrameStats::fps`) and the FPS pill show
    /// is the focused one, not the 4 Hz of the background frames.
    #[test]
    fn issue_66_frame_timing_after_background() {
        let ms = std::time::Duration::from_millis;
        let frame = ms(16);
        let mut now = Instant::now();
        let (mut last_tick, mut fps, mut dyn_timer) = (now, 60.0f32, 0.0f32);

        // Focused at 62.5 fps for a second.
        for _ in 0..60 {
            now += frame;
            let (dt, f) = frame_timing(RedrawPolicy::Continuous, last_tick, now, fps);
            assert!((dt - 0.016).abs() < 1.0e-3, "{dt}");
            (last_tick, fps) = (now, f);
            dyn_timer += dt;
        }
        let focused_fps = fps;
        assert!((focused_fps - 62.5).abs() < 1.0, "{focused_fps}");

        // Focus is lost 5 ms after the last frame; 4 background frames a second for 2 s.
        restart_timing_on_policy_change(
            RedrawPolicy::Continuous,
            RedrawPolicy::Throttled,
            now + ms(5),
            &mut last_tick,
            &mut dyn_timer,
        );
        assert_eq!(dyn_timer, 0.0, "dynamic resolution restarts its interval");
        for _ in 0..8 {
            now += THROTTLED_REDRAW_INTERVAL;
            let (dt, f) = frame_timing(RedrawPolicy::Throttled, last_tick, now, fps);
            assert!(dt <= 0.1, "{dt}");
            (last_tick, fps) = (now, f);
        }
        assert_eq!(fps, focused_fps, "background frames do not feed the frame rate");

        // Focus comes back 200 ms after the last background frame; the first focused frame is
        // drawn 16 ms later.
        let back = now + ms(200);
        restart_timing_on_policy_change(
            RedrawPolicy::Throttled,
            RedrawPolicy::Continuous,
            back,
            &mut last_tick,
            &mut dyn_timer,
        );
        let (dt, f) = frame_timing(RedrawPolicy::Continuous, last_tick, back + frame, fps);
        assert!((dt - 0.016).abs() < 1.0e-3, "the first focused frame steps by its own duration: {dt}");
        assert!((f - focused_fps).abs() < 1.0, "the frame rate is the focused one: {f}");

        // No change of rate: the clock runs on.
        let before = last_tick;
        restart_timing_on_policy_change(
            RedrawPolicy::Continuous,
            RedrawPolicy::Continuous,
            back + ms(30),
            &mut last_tick,
            &mut dyn_timer,
        );
        assert_eq!(last_tick, before);
    }

    #[test]
    fn jump_is_an_edge_and_jump_held_is_held() {
        let (map, warnings) =
            InputMap::parse_toml("[bindings]\njump = [\"Space\"]\ninteract = [\"KeyE\"]\nability_3 = [\"KeyQ\"]\n")
                .unwrap();
        assert!(warnings.is_empty(), "{warnings:?}");
        let pad = GamepadFrame { triggers: [0.25, 0.75], ..GamepadFrame::default() };
        let mut st = InputState::new();

        // Frame 1: Space, E and Q go down: press edges and held states are both set.
        st.press("Space", true);
        st.press("KeyE", true);
        st.press("KeyQ", true);
        let first = player_input(&map, &st, &pad, (0.0, 0.0), 0.0, 1.0 / 60.0);
        assert!(first.jump && first.jump_held);
        assert!(first.interact && first.interact_held);
        assert!(first.abilities[2] && first.abilities_held[2]);
        assert_eq!(first.abilities_held.iter().filter(|&&b| b).count(), 1);
        assert_eq!(first.triggers, [0.25, 0.75], "trigger axes come from the pad frame");
        st.end_frame();

        // Frame 2: still down. The edges are gone, the held states stay.
        let second = player_input(&map, &st, &pad, (0.0, 0.0), 0.0, 1.0 / 60.0);
        assert!(!second.jump && second.jump_held);
        assert!(!second.interact && second.interact_held);
        assert!(!second.abilities[2] && second.abilities_held[2]);
        st.end_frame();

        // Frame 3: released. Nothing is held.
        st.release("Space");
        st.release("KeyE");
        st.release("KeyQ");
        let third = player_input(&map, &st, &GamepadFrame::default(), (0.0, 0.0), 0.0, 1.0 / 60.0);
        assert!(!third.jump && !third.jump_held && !third.interact_held);
        assert_eq!(third.abilities_held, [false; manifold_gameplay::ABILITY_SLOTS]);
        assert_eq!(third.triggers, [0.0, 0.0]);
    }

    /// Issue 38: `V` (the default `toggle_view` binding) gives the press edge `toggle_view`, on
    /// the first frame only.
    #[test]
    fn toggle_view_comes_from_its_binding() {
        let map = InputMap::default();
        let pad = GamepadFrame::default();
        let mut st = InputState::new();
        st.press("KeyV", true);
        let first = player_input(&map, &st, &pad, (0.0, 0.0), 0.0, 1.0 / 60.0);
        assert!(first.toggle_view);
        st.end_frame();
        let second = player_input(&map, &st, &pad, (0.0, 0.0), 0.0, 1.0 / 60.0);
        assert!(!second.toggle_view, "an edge: held down it does not toggle again");
        st.release("KeyV");
        st.end_frame();
        st.press("KeyF", true);
        let other = player_input(&map, &st, &pad, (0.0, 0.0), 0.0, 1.0 / 60.0);
        assert!(!other.toggle_view && other.toggle_flashlight);
    }

    /// Issue 38: the start-up step adds the guests of `--players`, then puts every player in
    /// the view of `--third-person`.
    #[test]
    fn start_up_applies_the_flag_to_every_local_player() {
        use manifold_core::builder::WorldBuilder;
        use manifold_core::consts::mat;
        use manifold_core::world::{LevelMeta, Pose};
        let mut b = WorldBuilder::new();
        let r = b.euclidean_room(6, 6, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::CEIL_TILE, false, 0);
        let world = b.finish(LevelMeta { spawn: Pose::new(r.at(3, 3), 0.5, 0.5, 0.0), ..LevelMeta::default() });
        let session = manifold_gameplay::GameSession::new(
            world,
            manifold_assets::AssetRegistry::builtin_starter(),
            PostProfile::CleanModern,
        );
        let mut game = manifold_gameplay::StandardGame::new("start-up", session);
        let opts = AppOptions { local_players: 2, start_view: Some(ViewMode::ThirdPerson), ..AppOptions::default() };
        start_local_players(&mut game, &opts);
        let s = game.session();
        assert_eq!(s.player_count(), 2);
        assert_eq!(s.view_mode(0), ViewMode::ThirdPerson);
        assert_eq!(s.view_mode(1), ViewMode::ThirdPerson);

        // Without the flag nothing but the guests changes; one player adds no guest.
        let mut b = WorldBuilder::new();
        let r = b.euclidean_room(4, 4, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::CEIL_TILE, false, 0);
        let world = b.finish(LevelMeta { spawn: Pose::new(r.at(2, 2), 0.5, 0.5, 0.0), ..LevelMeta::default() });
        let session = manifold_gameplay::GameSession::new(
            world,
            manifold_assets::AssetRegistry::builtin_starter(),
            PostProfile::CleanModern,
        );
        let mut game = manifold_gameplay::StandardGame::new("start-up", session);
        start_local_players(&mut game, &AppOptions::default());
        assert_eq!(game.session().player_count(), 1);
        assert_eq!(game.session().view_mode(0), ViewMode::FirstPerson);
    }

    /// Issue 46: a pad press that a menu or dialogue used (`set_gamepad` with `edges` false, as
    /// `handle_gamepad` does) gives no press edge, but the button reads as held for as long as it
    /// stays down, as `PlayerInput`'s rustdoc says.
    #[test]
    fn a_press_used_by_a_menu_reads_as_held_without_an_edge() {
        let (map, warnings) = InputMap::parse_toml("[bindings]\njump = [\"GamepadSouth\"]\n").unwrap();
        assert!(warnings.is_empty(), "{warnings:?}");
        let south = 1u32; // bit 0: GamepadSouth
        let down = GamepadFrame { pressed_mask: south, held_mask: south, ..GamepadFrame::default() };
        let still_down = GamepadFrame { held_mask: south, ..GamepadFrame::default() };
        let mut st = InputState::new();

        // South closes the pause menu: its press goes to the menu.
        st.set_gamepad(&down, false);
        let first = player_input(&map, &st, &down, (0.0, 0.0), 0.0, 1.0 / 60.0);
        assert!(!first.jump && first.jump_held, "{first:?}");
        st.end_frame();
        // The menu is closed and South is still down: held, and still no edge.
        st.set_gamepad(&still_down, true);
        let second = player_input(&map, &st, &still_down, (0.0, 0.0), 0.0, 1.0 / 60.0);
        assert!(!second.jump && second.jump_held, "{second:?}");
    }

    #[test]
    fn pause_menu_save_checkpoint_restores_playing_and_refuses_end_states() {
        use manifold_core::builder::WorldBuilder;
        use manifold_core::consts::mat;
        use manifold_core::world::{LevelMeta, Pose};
        use manifold_gameplay::LevelDescriptor;

        let mut b = WorldBuilder::new();
        let r = b.euclidean_room(6, 6, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::CEIL_TILE, false, 0);
        let world = b.finish(LevelMeta { spawn: Pose::new(r.at(3, 3), 0.5, 0.5, 0.0), ..LevelMeta::default() });
        let desc = LevelDescriptor::from_world("test_cp", "Test CP", world, PostProfile::CleanModern);
        let mut mgr = LevelManager::from_descriptors(
            "Test",
            manifold_assets::AssetRegistry::builtin_starter(),
            vec![desc],
            Some("test_cp"),
            false,
        )
        .unwrap();

        // Pause menu opened during Playing pauses the session; selecting Save Checkpoint must
        // restore Playing before saving rather than rejecting on the menu's Paused status.
        let mut ui = UiController::new();
        let mut menu_pause = MenuPause::default();
        ui.open_pause();
        menu_pause.enter(&mut mgr.session_mut().status);
        assert_eq!(mgr.session().status, GameStatus::Paused);

        ui.selected = 5;
        let cmd = ui.handle_nav(UiNav::Confirm, &UiRenderContext::default());
        assert_eq!(cmd, Some(UiCommand::SaveCheckpoint));
        assert!(!ui.is_menu_open());

        mgr.session_mut().player.pose.x = 0.75;
        assert!(save_checkpoint_through_menu(&mut mgr, &mut menu_pause, ui.is_menu_open()));
        assert_eq!(mgr.session().status, GameStatus::Playing);
        assert!(!menu_pause.is_active());

        // Restoring brings back the saved Playing position.
        mgr.session_mut().player.pose.x = 0.25;
        assert!(mgr.restore_checkpoint().unwrap());
        assert!((mgr.session().player.pose.x - 0.75).abs() < 1e-6);
        assert_eq!(mgr.session().status, GameStatus::Playing);

        // Saving while a menu remains open succeeds and keeps the session paused.
        menu_pause.enter(&mut mgr.session_mut().status);
        assert_eq!(mgr.session().status, GameStatus::Paused);
        assert!(save_checkpoint_through_menu(&mut mgr, &mut menu_pause, true));
        assert_eq!(mgr.session().status, GameStatus::Paused);
        assert!(menu_pause.is_active());
        menu_pause.leave(&mut mgr.session_mut().status);
        assert_eq!(mgr.session().status, GameStatus::Playing);

        // Pause menu opened on GameOver, Victory, or an already-Paused session still refuses.
        for status in [GameStatus::GameOver, GameStatus::Victory, GameStatus::Paused] {
            mgr.session_mut().status = status;
            let mut mp = MenuPause::default();
            mp.enter(&mut mgr.session_mut().status);
            assert!(!save_checkpoint_through_menu(&mut mgr, &mut mp, false), "must refuse from {status:?}");
            assert_eq!(mgr.session().status, status);
        }
    }

    #[test]
    fn pending_reset_history_survives_skipped_surface_frame() {
        let mut uploaded_gen = 1u64;
        let mut pending = false;

        // Level switches on frame 1; an Outdated/Lost surface returns before submission, so
        // `pending` stays latched even though `uploaded_gen` already caught up.
        assert!(latch_level_switch(2, &mut uploaded_gen, &mut pending));
        assert_eq!(uploaded_gen, 2);
        assert!(pending);

        // Frame 2 sees the same generation, yet must still reset temporal history.
        assert!(!latch_level_switch(2, &mut uploaded_gen, &mut pending));
        assert!(pending, "reset_history must survive an Outdated/Lost frame");

        // Once frame 2 submits, the pending reset clears until another level switch happens.
        pending = false;
        assert!(!latch_level_switch(2, &mut uploaded_gen, &mut pending));
        assert!(!pending);
    }

    #[test]
    fn focus_loss_clears_primary_and_guest_inputs() {
        let map = InputMap::default();
        let south = 1u32; // bit 0: GamepadSouth
        let pad_down = GamepadFrame { pressed_mask: south, held_mask: south, ..GamepadFrame::default() };

        let mut primary = InputState::new();
        primary.press("KeyW", true);
        primary.set_gamepad(&pad_down, true);

        let mut guests = vec![InputState::new(), InputState::new()];
        for g in &mut guests {
            g.set_gamepad(&pad_down, true);
        }

        assert!(primary.action_held(&map, InputAction::MoveForward));
        assert!(guests.iter().all(|g| g.action_held(&map, InputAction::Jump)));

        clear_all_inputs(&mut primary, &mut guests);

        assert!(!primary.action_held(&map, InputAction::MoveForward));
        assert!(!primary.action_pressed(&map, InputAction::MoveForward));
        assert!(!primary.action_held(&map, InputAction::Jump));
        for g in &guests {
            assert!(!g.action_held(&map, InputAction::Jump));
            assert!(!g.action_pressed(&map, InputAction::Jump));
        }
    }

    #[test]
    fn simulate_flag_parses_and_runs_headless_without_gpu() {
        let args: Vec<String> = ["--simulate", "0.25"].iter().map(|s| (*s).into()).collect();
        let opts = AppOptions::from_args(&args);
        assert_eq!(opts.simulate_secs, Some(0.25));
        assert!(opts.unknown_flags.is_empty());

        let bad: Vec<String> = ["--simulate", "-1.0"].iter().map(|s| (*s).into()).collect();
        assert_eq!(AppOptions::from_args(&bad).simulate_secs, None);

        let mut b = manifold_core::builder::WorldBuilder::new();
        let r = b.grid(4, 4);
        let world = b.finish(manifold_core::world::LevelMeta {
            spawn: manifold_core::world::Pose::new(r.at(1, 1), 0.5, 0.5, 0.0),
            ..manifold_core::world::LevelMeta::default()
        });
        let desc = manifold_gameplay::LevelDescriptor::from_world(
            "sim_test",
            "Sim Test",
            world,
            manifold_core::view::PostProfile::CleanModern,
        );
        let mgr = manifold_gameplay::LevelManager::from_descriptors(
            "Sim",
            manifold_assets::AssetRegistry::empty(),
            vec![desc],
            Some("sim_test"),
            false,
        )
        .unwrap();
        let mut game = manifold_gameplay::ManagedGame::new(mgr);
        let stats = run_headless_simulate(&mut game, &opts, 0.25, |_, _| Vec::new());
        assert_eq!(stats.frames, (0.25 / HEADLESS_DT).ceil() as u32);
        assert_eq!(stats.tick_secs.len(), stats.frames as usize);
        assert_eq!(stats.visual_build_secs.len(), stats.frames as usize);
        assert!(stats.median_tick_ms() >= 0.0 && stats.p90_tick_ms() >= stats.median_tick_ms());
        assert!(stats.median_visual_ms() >= 0.0 && stats.p90_visual_ms() >= stats.median_visual_ms());
    }

    /// Issue #164: the luminaire hum follows `session.audio.ambient_hum` on every frame the window
    /// loop hands to the audio engine (here with no stepped frame, as while paused), with no
    /// window and no audio device.
    #[test]
    fn issue_164_the_frame_hand_off_sets_the_hum_from_the_session() {
        use manifold_assets::AssetRegistry;
        use manifold_core::builder::WorldBuilder;
        use manifold_core::consts::mat;
        use manifold_core::world::{LevelMeta, Pose};
        use manifold_gameplay::{AMBIENT_HUM_INDOOR, AMBIENT_HUM_SKY, AmbientHum, GameSession};

        let session_with_sky = |sky: bool| {
            let mut b = WorldBuilder::new();
            let r = b.euclidean_room(3, 3, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::CEIL_TILE, false, 0);
            let mut world = b.finish(LevelMeta { spawn: Pose::new(r.at(1, 1), 0.5, 0.5, 0.0), ..LevelMeta::default() });
            world.meta.sky.enabled = sky;
            GameSession::new(world, AssetRegistry::builtin_starter(), PostProfile::CleanModern)
        };
        let engine = AudioEngine::silent();
        let hum_after = |session: &GameSession| {
            apply_frame_audio(&engine, session.ambient_hum_gain(), None);
            engine.with_center(|ac| ac.ambient_hum_gain).expect("the audio centre")
        };

        let mut indoor = session_with_sky(false);
        assert_eq!(indoor.audio.ambient_hum, AmbientHum::Off, "off by default");
        assert_eq!(hum_after(&indoor), 0.0);
        indoor.audio.ambient_hum = AmbientHum::Auto;
        assert_eq!(hum_after(&indoor), AMBIENT_HUM_INDOOR);
        assert_eq!(AMBIENT_HUM_INDOOR, 0.045);
        let mut outdoor = session_with_sky(true);
        outdoor.audio.ambient_hum = AmbientHum::Auto;
        assert_eq!(hum_after(&outdoor), AMBIENT_HUM_SKY);
        assert_eq!(AMBIENT_HUM_SKY, 0.012);

        for (level, want) in [(0.1, 0.1), (0.5, 0.2), (-1.0, 0.0), (f32::NAN, 0.0)] {
            indoor.audio.ambient_hum = AmbientHum::Level(level);
            assert_eq!(hum_after(&indoor), want, "Level({level})");
        }
        // Back to off: the next frame silences it again.
        indoor.audio.ambient_hum = AmbientHum::Off;
        assert_eq!(hum_after(&indoor), 0.0);
    }
}
