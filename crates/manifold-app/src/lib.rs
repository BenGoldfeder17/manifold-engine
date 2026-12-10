//! # Manifold App (`manifold-app`)
//!
//! Cross-platform native game runner built on `winit` + `wgpu` (Windows DX12/Vulkan, Linux Vulkan,
//! and Apple Silicon macOS Metal) with integrated:
//! - Remappable keyboard/mouse/gamepad input (`manifold-input`, `assets/config/controls.toml`, `gilrs`).
//! - Interactive Pause Menu, Level Select, Audio Center & Ray-Tracing Settings, Health/Ammo/Inventory
//!   HUD, and Dialogue overlay (`manifold-ui`).
//! - Dynamic colored portal-unfolded lighting, custom image PBR texture arrays, and `--headless-shot`.
//!
//! Every frame, in the window and headless alike, a game is advanced with [`tick_game`]:
//! `before_step` -> `GameSession::step` -> `on_tick` -> `on_level_loaded` (when the level
//! changed). [`run_scripted_shot`] drives a game headlessly for a number of frames with
//! scripted input and saves the last frame as a PNG.

#![forbid(unsafe_code)]

use manifold_assets::AtlasImage;
use manifold_audio::{AudioBus, AudioEngine};
use manifold_core::view::{GameStatus, PostProfile};
use manifold_gameplay::{ManifoldGame, PlayerInput, SessionStepOut};
use manifold_input::{GamepadFrame, GamepadPoller, InputAction, InputMap, InputState};
use manifold_render::{
    BackendPreference, DebugView, FrameScene, QualityPreset, RayQuality, RenderConfig, Renderer,
    UpscaleMode, create_headless_context,
};
use manifold_ui::{UiCommand, UiController, UiLevelItem, UiNav, UiRenderContext, UiSettingsSnapshot};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::{
    DeviceEvent, DeviceId, ElementState, MouseButton, MouseScrollDelta, WindowEvent,
};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Fullscreen, Window, WindowId};

/// Environment variable naming the assets folder (checked after [`AppOptions::assets_dir`]).
pub const ASSETS_DIR_ENV: &str = "MANIFOLD_ASSETS_DIR";

/// Fixed simulation step used by the headless runners.
pub const HEADLESS_DT: f32 = 1.0 / 60.0;

#[derive(Clone, Debug)]
pub struct AppOptions {
    pub initial_size: (u32, u32),
    pub backend: BackendPreference,
    pub render_config: RenderConfig,
    /// Optional headless screenshot path (`--headless-shot <file.png>`).
    pub headless_shot: Option<PathBuf>,
    /// Folder holding the game's assets (`config/controls.toml`, `audio/`, `music/`, ...).
    /// `None` means search for it; see [`find_assets_dir`].
    pub assets_dir: Option<PathBuf>,
    /// Open the window borderless fullscreen on the current monitor (`--fullscreen`;
    /// `--windowed` turns it off again). `F11` still toggles it at runtime, and the renderer
    /// takes its size from the window, so `initial_size` only matters in a window.
    pub fullscreen: bool,
}

impl Default for AppOptions {
    fn default() -> Self {
        Self {
            initial_size: (1280, 720),
            backend: BackendPreference::Auto,
            render_config: RenderConfig::default(),
            headless_shot: None,
            assets_dir: None,
            fullscreen: false,
        }
    }
}

impl AppOptions {
    /// Parse `--headless-shot <path>`, `--size WxH`, `--backend vulkan|dx12|metal`, `--quality`,
    /// `--assets <dir>` and `--fullscreen` / `--windowed` (the last one given wins) from
    /// `std::env::args()`. Values that cannot be parsed are reported on stderr and the default
    /// is kept.
    pub fn from_env_args() -> Self {
        let args: Vec<String> = std::env::args().skip(1).collect();
        Self::from_args(&args)
    }

    /// Same as [`AppOptions::from_env_args`] for an explicit argument list.
    pub fn from_args(args: &[String]) -> Self {
        let mut opts = Self::default();
        let mut i = 0;
        while i < args.len() {
            let value = args.get(i + 1);
            match (args[i].as_str(), value) {
                ("--fullscreen", _) => opts.fullscreen = true,
                ("--windowed", _) => opts.fullscreen = false,
                ("--headless-shot", Some(v)) => {
                    opts.headless_shot = Some(PathBuf::from(v));
                    i += 1;
                }
                ("--assets", Some(v)) => {
                    opts.assets_dir = Some(PathBuf::from(v));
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
                    opts.render_config.quality = match v.to_ascii_lowercase().as_str() {
                        "off" => RayQuality::Off,
                        "low" => RayQuality::Low,
                        "high" => RayQuality::High,
                        "ultra" => RayQuality::Ultra,
                        other => {
                            eprintln!("manifold-app: unknown --quality '{other}', using high");
                            RayQuality::High
                        }
                    };
                    i += 1;
                }
                _ => {}
            }
            i += 1;
        }
        opts
    }

    /// The assets folder to use: [`AppOptions::assets_dir`], then `$MANIFOLD_ASSETS_DIR`, then
    /// `./assets`, then an `assets` folder beside the executable or in one of its parent
    /// folders. Says on stderr which one was picked when it came from the environment variable
    /// or the executable's location, and when none was found (the game then runs on built-in
    /// content). A game that loads its own content should resolve once and store the result in
    /// [`AppOptions::assets_dir`] so the app uses the same folder.
    pub fn resolved_assets_dir(&self) -> Option<PathBuf> {
        let env = std::env::var_os(ASSETS_DIR_ENV).map(PathBuf::from);
        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        let exe = std::env::current_exe().ok();
        match find_assets_dir(self.assets_dir.as_deref(), env.as_deref(), &cwd, exe.as_deref()) {
            Some((dir, AssetsDirSource::WorkingDir | AssetsDirSource::Explicit)) => Some(dir),
            Some((dir, source)) => {
                eprintln!("manifold-app: using assets from {} ({})", dir.display(), source.describe());
                Some(dir)
            }
            None => {
                if let Some(explicit) = &self.assets_dir {
                    eprintln!(
                        "manifold-app: --assets folder '{}' does not exist",
                        explicit.display()
                    );
                }
                eprintln!(
                    "manifold-app: no assets folder found (set {ASSETS_DIR_ENV} or pass --assets <dir>); using built-in content"
                );
                None
            }
        }
    }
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
pub fn tick_game<G: ManifoldGame + ?Sized>(game: &mut G, mut input: PlayerInput, dt: f32) -> SessionStepOut {
    let gen_before = game.world_generation();
    game.before_step(&mut input, dt);
    let out = game.session_mut().step(&input, dt);
    game.on_tick(&out.events, dt);
    if game.world_generation() != gen_before {
        game.on_level_loaded();
    }
    out
}

/// Run `game` for `frames` frames at [`HEADLESS_DT`] without a GPU: each frame `script` gets
/// the game and the frame index (to stage the scene) and returns that frame's input, the game
/// is advanced with [`tick_game`], and `each_frame` is called with the game, the frame index,
/// the step output and whether the level was replaced since the previous frame.
pub fn drive_scripted_frames<G, S, F>(game: &mut G, frames: u32, mut script: S, mut each_frame: F)
where
    G: ManifoldGame,
    S: FnMut(&mut G, u32) -> PlayerInput,
    F: FnMut(&mut G, u32, &SessionStepOut, bool),
{
    let mut generation = game.world_generation();
    for frame in 0..frames {
        let input = script(game, frame);
        let out = tick_game(game, input, HEADLESS_DT);
        let now = game.world_generation();
        let level_changed = now != generation;
        generation = now;
        each_frame(game, frame, &out, level_changed);
    }
}

/// Run a [`ManifoldGame`] either in a live interactive window or headlessly if `--headless-shot` was passed.
///
/// Returns `Err` with a readable message when the window, surface, GPU adapter or device
/// cannot be created.
pub fn run_game<G: ManifoldGame + 'static>(mut game: G, opts: AppOptions) -> Result<(), String> {
    if let Some(shot_path) = opts.headless_shot.clone() {
        return run_scripted_shot(
            &mut game,
            &opts,
            4,
            |_, _| PlayerInput::default(),
            &shot_path,
        );
    }

    let event_loop = EventLoop::new().map_err(|e| format!("failed creating event loop: {e}"))?;
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut runner = WindowRunner::new(game, opts);
    event_loop
        .run_app(&mut runner)
        .map_err(|e| format!("event loop error: {e}"))?;
    match runner.startup_error.take() {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

fn upload_session_assets(
    renderer: &mut Renderer,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    sess: &manifold_gameplay::GameSession,
) {
    renderer.upload_cells(device, queue, &sess.gpu_cells);
    if !sess.assets.mesh_textures.is_empty() {
        renderer.upload_mesh_textures(device, queue, &sess.assets.mesh_textures);
    }
    if !sess.assets.large_mesh_textures.is_empty() {
        renderer.upload_large_mesh_textures(device, queue, &sess.assets.large_mesh_textures);
    }
    if !sess.assets.custom_pbr_layers.is_empty() {
        renderer.upload_custom_pbr_materials(
            device,
            queue,
            &sess.assets.custom_pbr_layers,
            &sess.assets.custom_pbr_slots,
            &sess.assets.custom_pbr_emissive,
        );
    }
    renderer.upload_vfx_atlases(device, queue, &sess.assets);
    renderer.upload_placed_decals(device, queue, sess.placed_decals());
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
    // Both counters only grow, so their sum changes whenever either array does.
    let rev = sess.assets.mesh_textures_revision() + sess.assets.large_mesh_textures_revision();
    if rev != *uploaded {
        *uploaded = rev;
        // The registry only appends layers: upload just the new ones.
        renderer.append_mesh_textures(device, queue, &sess.assets.mesh_textures);
        renderer.append_large_mesh_textures(device, queue, &sess.assets.large_mesh_textures);
    }
    // Sprite kinds and decals added at runtime, and placed decals (the renderer remembers the
    // revisions it drew).
    renderer.sync_vfx_atlases(device, queue, &sess.assets);
    renderer.sync_placed_decals(device, queue, sess.decals_revision(), sess.placed_decals());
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
) -> FrameScene<'a> {
    FrameScene {
        world: Some(&sess.world),
        camera: sess.player.camera(&sess.world),
        flashlight: sess.flashlight_state(),
        sprites,
        meshes: Some(meshes),
        dynamic_lights: dyn_lights,
        sky: sess.world.meta.sky,
        fog_color: sess.world.meta.fog_color,
        fog_density: sess.world.meta.fog_density,
        light_color: sess.world.meta.light_color,
        time_secs: sess.elapsed_secs,
        post: sess.post,
        hud: Some(&sess.hud),
        hud_overlay_rgba: overlay,
        reset_history,
        view_player: 0,
    }
}

/// Drive `game` headlessly for `frames` frames with scripted input and save the last frame to
/// `path` as a PNG.
///
/// Each frame, `script` gets the game and the frame index and returns that frame's
/// [`PlayerInput`]; it can also stage the scene (move the player, open a dialogue, change
/// cells). The game is advanced with [`tick_game`] at [`HEADLESS_DT`], queued audio is drained
/// into a silent [`AudioEngine`], changed cells are re-uploaded, a level switch re-uploads the
/// whole session, and every frame is rendered (so temporal effects settle) with the HUD
/// overlay. `--headless-shot` calls this with 4 frames of empty input.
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
    let ctx = create_headless_context(opts.backend)?;
    let mut cfg = opts.render_config;
    cfg.output_size = opts.initial_size;

    let mut renderer = Renderer::new(
        &ctx.device,
        &ctx.queue,
        &ctx.info,
        wgpu::TextureFormat::Rgba8Unorm,
        cfg,
    );
    upload_session_assets(&mut renderer, &ctx.device, &ctx.queue, game.session());
    let mut mesh_tex_rev = game.session().assets.mesh_textures_revision();
    let audio = AudioEngine::silent();

    let ui = UiController::new();
    let mut rgba = Vec::new();
    let mut out_w = 0;
    let mut out_h = 0;
    let mut render_error: Option<String> = None;
    drive_scripted_frames(game, frames.max(1), script, |game, frame_i, out, level_changed| {
        game.sync_audio(&audio);
        let sess = game.session();
        if level_changed {
            upload_session_assets(&mut renderer, &ctx.device, &ctx.queue, sess);
        } else {
            upload_dirty_cells(&mut renderer, &ctx.queue, sess, &out.dirty_cells);
        }
        sync_mesh_textures(&mut renderer, &ctx.device, &ctx.queue, sess, &mut mesh_tex_rev);
        let (meshes, sprites) = sess.build_visual_entities();
        let dyn_lights = sess.build_dynamic_lights();
        let ui_ctx = sess.build_ui_context(Vec::new(), UiSettingsSnapshot::default(), None);
        let ui_rgba = ui.render_rgba(&ui_ctx, cfg.output_size.0, cfg.output_size.1);
        let overlay = (cfg.debug_view == DebugView::None).then_some(ui_rgba.as_slice());
        let scene = frame_scene(
            sess,
            &meshes,
            &sprites,
            &dyn_lights,
            overlay,
            frame_i == 0 || level_changed,
        );
        let res = renderer.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
        if res.0.is_empty() && render_error.is_none() {
            render_error = Some("renderer returned an empty frame".into());
        }
        rgba = res.0;
        out_w = res.1;
        out_h = res.2;
    });
    if let Some(e) = render_error {
        return Err(e);
    }

    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("failed creating '{}': {e}", parent.display()))?;
    }
    let img = AtlasImage {
        width: out_w,
        height: out_h,
        rgba,
    };
    std::fs::write(path, img.encode_png()?)
        .map_err(|e| format!("failed writing '{}': {e}", path.display()))?;
    println!(
        "Saved headless screenshot ({}x{}, {} frames) on {} [{}] using {} -> {}",
        out_w,
        out_h,
        frames.max(1),
        ctx.report.name,
        ctx.report.backend,
        renderer.active_upscaler().as_str(),
        path.display()
    );
    Ok(())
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

struct GpuWindowState {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    surface_config: wgpu::SurfaceConfiguration,
    device: wgpu::Device,
    queue: wgpu::Queue,
    renderer: Renderer,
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

impl<G: ManifoldGame> WindowRunner<G> {
    fn new(mut game: G, opts: AppOptions) -> Self {
        let assets_dir = opts.resolved_assets_dir();
        let audio = AudioEngine::start_with_assets(assets_dir.as_deref());
        game.sync_audio(&audio);
        let uploaded_generation = game.world_generation();
        let input_map = match &assets_dir {
            Some(dir) => InputMap::load_or_default(&dir.join("config/controls.toml")),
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
                ray_quality_label: format!("{:?}", gpu.renderer.config.quality),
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

        let mut ctx = self
            .game
            .session()
            .build_ui_context(levels, settings, active_music);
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
        if !self.game.session().has_open_dialogue() {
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
                if let Some(mgr) = self.game.level_manager_mut() {
                    mgr.save_checkpoint();
                    mgr.session_mut().show_message("CHECKPOINT SAVED [F5]", 2.2);
                    self.audio.play_ui("terminal_chime", 0.9);
                } else {
                    self.game
                        .session_mut()
                        .show_message("CHECKPOINTS NEED A LEVEL MANAGER", 2.2);
                }
                if !self.ui.is_menu_open() {
                    self.resume_from_menu();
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
                    gpu.renderer.config.quality = match gpu.renderer.config.quality {
                        RayQuality::Off => RayQuality::Low,
                        RayQuality::Low => RayQuality::High,
                        RayQuality::High => RayQuality::Ultra,
                        RayQuality::Ultra => RayQuality::Off,
                    };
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
        let ctx = self.build_ui_context();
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
            InputAction::QuickLoad => {
                self.execute_ui_command(UiCommand::RestoreCheckpoint, event_loop)
            }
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
                self.game.session_mut().show_message(
                    if muted {
                        "AUDIO CENTER: MUSIC MUTED [M]"
                    } else {
                        "AUDIO CENTER: MUSIC ACTIVE [M]"
                    },
                    2.0,
                );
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
        if self.ui.is_menu_open() || self.game.session().has_open_dialogue() {
            self.mouse_delta = (0.0, 0.0);
            self.scroll_delta = 0.0;
            self.input.end_frame();
            return PlayerInput::default();
        }
        let map = &self.input_map;
        let st = &self.input;
        let held = |a| st.action_held(map, a);
        let pressed = |a| st.action_pressed(map, a);

        let kb_fwd = (held(InputAction::MoveForward) as i32 - held(InputAction::MoveBackward) as i32) as f32;
        let kb_right = (held(InputAction::MoveRight) as i32 - held(InputAction::MoveLeft) as i32) as f32;

        let sens = map.mouse_sensitivity;
        let invert = if map.invert_y { -1.0 } else { 1.0 };
        let (mdx, mdy) = self.mouse_delta;
        let zoom_d = self.scroll_delta;

        let yaw_delta = (if self.cursor_captured { mdx * sens } else { 0.0 })
            + gp.look_yaw_rate * map.gamepad_look_speed * dt;
        let pitch_delta = ((if self.cursor_captured { mdy * sens } else { 0.0 })
            + gp.look_pitch_rate * map.gamepad_look_speed * dt)
            * invert;

        let input = PlayerInput {
            move_forward: (kb_fwd + gp.move_forward).clamp(-1.0, 1.0),
            move_right: (kb_right + gp.move_right).clamp(-1.0, 1.0),
            look_yaw_delta: yaw_delta,
            look_pitch_delta: pitch_delta,
            sprint: held(InputAction::Sprint),
            crouch: held(InputAction::Crouch),
            jump: pressed(InputAction::Jump),
            fire: pressed(InputAction::PrimaryFire),
            fire_held: held(InputAction::PrimaryFire),
            throw_prop: pressed(InputAction::SecondaryThrow),
            toggle_flashlight: pressed(InputAction::Flashlight),
            interact: pressed(InputAction::Interact),
            drop_marker: pressed(InputAction::DropMarker),
            zoom_delta: zoom_d * 0.15,
            abilities: std::array::from_fn(|i| {
                InputAction::ABILITIES.get(i).is_some_and(|&a| pressed(a))
            }),
            aim_held: held(InputAction::Aim),
            reload: pressed(InputAction::Reload),
            scroll: zoom_d,
        };
        self.mouse_delta = (0.0, 0.0);
        self.scroll_delta = 0.0;
        self.input.end_frame();
        input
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
        } else if self.game.session().has_open_dialogue() {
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
                    KeyCode::ArrowDown | KeyCode::KeyS => {
                        self.dispatch_ui_nav(UiNav::Down, event_loop)
                    }
                    KeyCode::Enter | KeyCode::KeyE | KeyCode::Space => {
                        self.dispatch_ui_nav(UiNav::Confirm, event_loop)
                    }
                    _ => {}
                }
            }
            true
        } else if code == KeyCode::F11 {
            if let Some(gpu) = &self.gpu {
                let next = if gpu.window.fullscreen().is_some() {
                    None
                } else {
                    Some(Fullscreen::Borderless(None))
                };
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
        } else if let Some(action) = Self::HOTKEYS
            .into_iter()
            .find(|&a| self.key_matches_action(code, a))
        {
            self.run_hotkey(action, event_loop)
        } else {
            false
        };
        self.input.press(&name, !consumed);
    }

    fn handle_gamepad(&mut self, gp: &GamepadFrame, event_loop: &ActiveEventLoop) {
        let route = gamepad_route(
            self.ui.is_menu_open(),
            self.game.session().has_open_dialogue(),
        );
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
}

impl<G: ManifoldGame> ApplicationHandler for WindowRunner<G> {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.gpu.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title(self.game.title())
            .with_inner_size(PhysicalSize::new(
                self.opts.initial_size.0,
                self.opts.initial_size.1,
            ))
            .with_fullscreen(self.opts.fullscreen.then_some(Fullscreen::Borderless(None)));
        let window = match event_loop.create_window(attrs) {
            Ok(w) => Arc::new(w),
            Err(e) => return self.fail_startup(event_loop, format!("could not create a window: {e}")),
        };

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
                return self.fail_startup(event_loop, format!("could not create a drawing surface for the window: {e}"));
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
        let (device, queue) = match pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("manifold-window-device"),
                required_features: wgpu::Features::empty(),
                required_limits: limits,
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
                memory_hints: wgpu::MemoryHints::Performance,
                trace: wgpu::Trace::Off,
            },
        )) {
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

        let mut rcfg = self.opts.render_config;
        rcfg.output_size = (w, h);
        let mut renderer = Renderer::new(&device, &queue, &info, surface_config.format, rcfg);
        upload_session_assets(&mut renderer, &device, &queue, self.game.session());
        self.uploaded_generation = self.game.world_generation();
        self.uploaded_mesh_tex_rev = self.game.session().assets.mesh_textures_revision();

        self.gpu = Some(GpuWindowState {
            window,
            surface,
            surface_config,
            device,
            queue,
            renderer,
        });
        self.set_cursor_capture(true);
        self.last_tick = Instant::now();
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Focused(false) => {
                // Forget held keys and pending presses, and pause a running game so nothing
                // happens to the player while the window is in the background.
                self.input.clear();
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
                if self.ui.is_menu_open() || self.game.session().has_open_dialogue() {
                    let (w, h) = self
                        .gpu
                        .as_ref()
                        .map(|g| g.renderer.config.output_size)
                        .unwrap_or(self.opts.initial_size);
                    let ctx = self.build_ui_context();
                    if let Some(cmd) = self.ui.handle_pointer_move(
                        self.cursor_pos.0,
                        self.cursor_pos.1,
                        w,
                        h,
                        &ctx,
                    ) {
                        self.execute_ui_command(cmd, event_loop);
                    }
                }
            }
            WindowEvent::MouseInput {
                state: ElementState::Released,
                button,
                ..
            } => {
                if button == MouseButton::Left {
                    self.ui.handle_pointer_up();
                }
                if let Some(name) = mouse_button_name(button) {
                    self.input.release(name);
                }
            }
            WindowEvent::MouseInput {
                state: ElementState::Pressed,
                button,
                ..
            } => {
                if self.ui.is_menu_open() || self.game.session().has_open_dialogue() {
                    if button == MouseButton::Left {
                        let (w, h) = self
                            .gpu
                            .as_ref()
                            .map(|g| g.renderer.config.output_size)
                            .unwrap_or(self.opts.initial_size);
                        let ctx = self.build_ui_context();
                        let cmd = self.ui.handle_pointer_down(
                            self.cursor_pos.0,
                            self.cursor_pos.1,
                            w,
                            h,
                            &ctx,
                        );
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
                let now = Instant::now();
                let dt = (now - self.last_tick).as_secs_f32().min(0.1);
                self.last_tick = now;
                if dt > 1.0e-4 {
                    self.fps_smoothed = self.fps_smoothed * 0.90 + (1.0 / dt) * 0.10;
                }
                self.fps_display_age += dt;
                if self.fps_display_age >= 0.25 {
                    self.fps_display_age = 0.0;
                    self.fps_display = self.fps_smoothed.round();
                }
                if self.game.session().has_open_dialogue() && self.cursor_captured {
                    self.set_cursor_capture(false);
                }

                let pads = self
                    .gamepad
                    .poll_pads(self.input_map.gamepad_deadzone, self.input_map.gamepad_trigger_threshold);
                let gp = pads.merged;
                self.handle_gamepad(&gp, event_loop);

                let input = self.build_input(gp, dt);
                let step_out = tick_game(&mut self.game, input, dt);
                self.game.sync_audio(&self.audio);

                let hum = if self.game.session().world.meta.sky.enabled {
                    0.012
                } else {
                    0.045
                };
                self.audio
                    .submit_frame(&step_out.sound_cues, hum, step_out.threat_level);

                let ui_ctx = self.build_ui_context();
                let Some(gpu) = &mut self.gpu else { return };

                let mut level_switched = false;
                let cur_gen = self.game.world_generation();
                if cur_gen != self.uploaded_generation {
                    self.uploaded_generation = cur_gen;
                    level_switched = true;
                    gpu.window.set_title(self.game.title());
                    upload_session_assets(
                        &mut gpu.renderer,
                        &gpu.device,
                        &gpu.queue,
                        self.game.session(),
                    );
                } else {
                    upload_dirty_cells(
                        &mut gpu.renderer,
                        &gpu.queue,
                        self.game.session(),
                        &step_out.dirty_cells,
                    );
                }
                sync_mesh_textures(
                    &mut gpu.renderer,
                    &gpu.device,
                    &gpu.queue,
                    self.game.session(),
                    &mut self.uploaded_mesh_tex_rev,
                );

                let frame = match gpu.surface.get_current_texture() {
                    wgpu::CurrentSurfaceTexture::Success(tex) => tex,
                    wgpu::CurrentSurfaceTexture::Suboptimal(tex) => tex,
                    wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                        gpu.surface.configure(&gpu.device, &gpu.surface_config);
                        return;
                    }
                    _ => return,
                };

                let view = frame
                    .texture
                    .create_view(&wgpu::TextureViewDescriptor::default());
                let mut enc =
                    gpu.device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("manifold-window-frame"),
                        });

                {
                    let sess = self.game.session();
                    let (meshes, sprites) = sess.build_visual_entities();
                    let dyn_lights = sess.build_dynamic_lights();
                    let out_sz = gpu.renderer.config.output_size;
                    let show_ui = gpu.renderer.config.debug_view == DebugView::None
                        || self.ui.is_menu_open();
                    let ui_rgba = self.ui.render_rgba_cached(&ui_ctx, out_sz.0, out_sz.1);
                    let scene = frame_scene(
                        sess,
                        &meshes,
                        &sprites,
                        &dyn_lights,
                        if show_ui { Some(ui_rgba) } else { None },
                        level_switched,
                    );
                    gpu.renderer
                        .render_frame(&gpu.device, &gpu.queue, &mut enc, &view, &scene);
                }

                gpu.queue.submit([enc.finish()]);
                gpu.queue.present(frame);
            }
            _ => {}
        }
    }

    fn device_event(
        &mut self,
        _event_loop: &ActiveEventLoop,
        _device_id: DeviceId,
        event: DeviceEvent,
    ) {
        if let DeviceEvent::MouseMotion { delta: (dx, dy) } = event
            && self.cursor_captured
            && !self.ui.is_menu_open()
        {
            self.mouse_delta.0 += dx as f32;
            self.mouse_delta.1 += dy as f32;
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(gpu) = &self.gpu {
            gpu.window.request_redraw();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn app_options_parse_assets_and_reject_bad_values() {
        let args: Vec<String> = ["--assets", "x/assets", "--size", "0x0", "--quality", "ultra"]
            .iter()
            .map(|s| s.to_string())
            .collect();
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
}
