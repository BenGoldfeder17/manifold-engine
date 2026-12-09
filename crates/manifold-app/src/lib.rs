//! # Manifold App (`manifold-app`)
//!
//! Cross-platform native game runner built on `winit` + `wgpu` (Windows DX12/Vulkan, Linux Vulkan,
//! and Apple Silicon macOS Metal) with integrated:
//! - Remappable keyboard/mouse/gamepad input (`manifold-input`, `assets/config/controls.toml`, `gilrs`).
//! - Interactive Pause Menu, Level Select, Audio Center & Ray-Tracing Settings, Health/Ammo/Inventory
//!   HUD, and Dialogue overlay (`manifold-ui`).
//! - Dynamic colored portal-unfolded lighting, custom image PBR texture arrays, and `--headless-shot`.

#![forbid(unsafe_code)]

use manifold_assets::AtlasImage;
use manifold_audio::{AudioBus, AudioEngine};
use manifold_core::view::{GameStatus, PostProfile};
use manifold_gameplay::{ManifoldGame, PlayerInput};
use manifold_input::{GamepadFrame, GamepadPoller, InputAction, InputMap};
use manifold_render::{
    BackendPreference, DebugView, FrameScene, QualityPreset, RayQuality, RenderConfig, Renderer,
    UpscaleMode, create_headless_context,
};
use manifold_ui::{UiCommand, UiController, UiLevelItem, UiNav, UiRenderContext, UiSettingsSnapshot};
use std::collections::HashSet;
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

#[derive(Clone, Debug)]
pub struct AppOptions {
    pub initial_size: (u32, u32),
    pub backend: BackendPreference,
    pub render_config: RenderConfig,
    /// Optional headless screenshot path (`--headless-shot <file.png>`).
    pub headless_shot: Option<PathBuf>,
}

impl Default for AppOptions {
    fn default() -> Self {
        Self {
            initial_size: (1280, 720),
            backend: BackendPreference::Auto,
            render_config: RenderConfig::default(),
            headless_shot: None,
        }
    }
}

impl AppOptions {
    /// Parse `--headless-shot <path>`, `--size WxH`, `--backend vulkan|dx12|metal`, and `--quality` from `std::env::args()`.
    pub fn from_env_args() -> Self {
        let mut opts = Self::default();
        let args: Vec<String> = std::env::args().skip(1).collect();
        let mut i = 0;
        while i < args.len() {
            match args[i].as_str() {
                "--headless-shot" if i + 1 < args.len() => {
                    opts.headless_shot = Some(PathBuf::from(&args[i + 1]));
                    i += 1;
                }
                "--size" if i + 1 < args.len() => {
                    if let Some((w, h)) = parse_wh(&args[i + 1]) {
                        opts.initial_size = (w, h);
                        opts.render_config.output_size = (w, h);
                    }
                    i += 1;
                }
                "--backend" if i + 1 < args.len() => {
                    opts.backend = match args[i + 1].to_ascii_lowercase().as_str() {
                        "vulkan" | "vk" => BackendPreference::Vulkan,
                        "dx12" | "d3d12" => BackendPreference::Dx12,
                        "metal" | "mtl" => BackendPreference::Metal,
                        _ => BackendPreference::Auto,
                    };
                    i += 1;
                }
                "--quality" if i + 1 < args.len() => {
                    opts.render_config.quality = match args[i + 1].to_ascii_lowercase().as_str() {
                        "off" => RayQuality::Off,
                        "low" => RayQuality::Low,
                        "ultra" => RayQuality::Ultra,
                        _ => RayQuality::High,
                    };
                    i += 1;
                }
                _ => {}
            }
            i += 1;
        }
        opts
    }
}

fn parse_wh(s: &str) -> Option<(u32, u32)> {
    let (a, b) = s.split_once('x').or_else(|| s.split_once('X'))?;
    Some((a.parse().ok()?, b.parse().ok()?))
}

/// Run a [`ManifoldGame`] either in a live interactive window or headlessly if `--headless-shot` was passed.
pub fn run_game<G: ManifoldGame + 'static>(mut game: G, opts: AppOptions) -> Result<(), String> {
    if let Some(shot_path) = &opts.headless_shot {
        return run_headless_shot(&mut game, &opts, shot_path);
    }

    let event_loop = EventLoop::new().map_err(|e| format!("failed creating event loop: {e}"))?;
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut runner = WindowRunner::new(game, opts);
    event_loop
        .run_app(&mut runner)
        .map_err(|e| format!("event loop error: {e}"))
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
    if !sess.assets.custom_pbr_layers.is_empty() {
        renderer.upload_custom_pbr_materials(
            device,
            queue,
            &sess.assets.custom_pbr_layers,
            &sess.assets.custom_pbr_slots,
        );
    }
}

fn run_headless_shot<G: ManifoldGame>(
    game: &mut G,
    opts: &AppOptions,
    shot_path: &PathBuf,
) -> Result<(), String> {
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

    let ui = UiController::new();
    let mut rgba = Vec::new();
    let mut out_w = 0;
    let mut out_h = 0;
    for frame_i in 0..4 {
        let out = game.session_mut().step(&PlayerInput::default(), 1.0 / 60.0);
        game.on_tick(&out.events, 1.0 / 60.0);
        let sess = game.session();
        let (meshes, sprites) = sess.build_visual_entities();
        let dyn_lights = sess.build_dynamic_lights();
        let ui_ctx = sess.build_ui_context(Vec::new(), UiSettingsSnapshot::default(), None);
        let ui_rgba = ui.render_rgba(&ui_ctx, cfg.output_size.0, cfg.output_size.1);
        let scene = FrameScene {
            world: Some(&sess.world),
            camera: sess.player.camera(&sess.world),
            flashlight: sess.flashlight_state(),
            sprites: &sprites,
            meshes: Some(&meshes),
            dynamic_lights: &dyn_lights,
            sky: sess.world.meta.sky,
            fog_color: sess.world.meta.fog_color,
            fog_density: sess.world.meta.fog_density,
            light_color: sess.world.meta.light_color,
            time_secs: sess.elapsed_secs,
            post: sess.post,
            hud: Some(&sess.hud),
            hud_overlay_rgba: if cfg.debug_view == DebugView::None {
                Some(&ui_rgba)
            } else {
                None
            },
            reset_history: frame_i == 0,
        };
        let res = renderer.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
        rgba = res.0;
        out_w = res.1;
        out_h = res.2;
    }

    if let Some(parent) = shot_path.parent()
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
    std::fs::write(shot_path, img.encode_png()?)
        .map_err(|e| format!("failed writing '{}': {e}", shot_path.display()))?;
    println!(
        "Saved headless screenshot ({}x{}) on {} [{}] using {} -> {}",
        out_w,
        out_h,
        ctx.report.name,
        ctx.report.backend,
        renderer.active_upscaler().as_str(),
        shot_path.display()
    );
    Ok(())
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
    audio: AudioEngine,
    input_map: InputMap,
    gamepad: GamepadPoller,
    ui: UiController,
    uploaded_generation: u64,
    held_keys: HashSet<KeyCode>,
    one_shot_keys: HashSet<KeyCode>,
    mouse_left_pressed: bool,
    mouse_right_pressed: bool,
    mouse_delta: (f32, f32),
    cursor_pos: (f32, f32),
    scroll_delta: f32,
    cursor_captured: bool,
    show_minimap: bool,
    show_telemetry: bool,
    fps_smoothed: f32,
    last_tick: Instant,
}

impl<G: ManifoldGame> WindowRunner<G> {
    fn new(mut game: G, opts: AppOptions) -> Self {
        let audio = AudioEngine::start_or_silent();
        game.sync_audio(&audio);
        let uploaded_generation = game.world_generation();
        let input_map = InputMap::load_or_default(Path::new("assets/config/controls.toml"));
        Self {
            game,
            opts,
            gpu: None,
            audio,
            input_map,
            gamepad: GamepadPoller::new(),
            ui: UiController::new(),
            uploaded_generation,
            held_keys: HashSet::new(),
            one_shot_keys: HashSet::new(),
            mouse_left_pressed: false,
            mouse_right_pressed: false,
            mouse_delta: (0.0, 0.0),
            cursor_pos: (0.0, 0.0),
            scroll_delta: 0.0,
            cursor_captured: false,
            show_minimap: true,
            show_telemetry: true,
            fps_smoothed: 60.0,
            last_tick: Instant::now(),
        }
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

    fn is_action_held(&self, action: InputAction) -> bool {
        self.input_map.matches(action, |name| {
            self.held_keys.iter().any(|k| format!("{k:?}") == name)
        })
    }

    fn take_action_pressed(&mut self, action: InputAction) -> bool {
        let mut matched_key = None;
        for &k in &self.one_shot_keys {
            let kn = format!("{k:?}");
            if self.input_map.matches(action, |name| name == kn) {
                matched_key = Some(k);
                break;
            }
        }
        if let Some(k) = matched_key {
            self.one_shot_keys.remove(&k);
            return true;
        }
        false
    }

    fn key_matches_action(&self, code: KeyCode, action: InputAction) -> bool {
        let kn = format!("{code:?}");
        self.input_map.matches(action, |name| name == kn)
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
        ctx.fps = self.fps_smoothed;
        ctx
    }

    fn execute_ui_command(&mut self, cmd: UiCommand, event_loop: &ActiveEventLoop) {
        match cmd {
            UiCommand::Resume => {
                self.game.session_mut().status = GameStatus::Playing;
                self.set_cursor_capture(true);
            }
            UiCommand::SaveCheckpoint => {
                if let Some(mgr) = self.game.level_manager_mut() {
                    mgr.save_checkpoint();
                    mgr.session_mut().show_message("CHECKPOINT SAVED [F5]", 2.2);
                    self.audio.play_ui("terminal_chime", 0.9);
                }
                self.game.session_mut().status = GameStatus::Playing;
                self.set_cursor_capture(true);
            }
            UiCommand::RestoreCheckpoint => {
                if let Some(mgr) = self.game.level_manager_mut() {
                    let _ = mgr.restore_checkpoint();
                }
                self.game.session_mut().status = GameStatus::Playing;
                self.set_cursor_capture(true);
            }
            UiCommand::LoadLevel(id) => {
                if let Some(mgr) = self.game.level_manager_mut() {
                    let _ = mgr.load_level(&id);
                }
                self.game.session_mut().status = GameStatus::Playing;
                self.set_cursor_capture(true);
            }
            UiCommand::NextLevel => {
                if let Some(mgr) = self.game.level_manager_mut() {
                    let _ = mgr.load_next_level();
                }
                self.game.session_mut().status = GameStatus::Playing;
                self.set_cursor_capture(true);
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
                self.ui.dialogue_selected = 0;
                if !self.game.session().has_open_dialogue() {
                    self.set_cursor_capture(true);
                }
            }
            UiCommand::DismissDialogue => {
                self.game.session_mut().dismiss_dialogue();
                self.ui.dialogue_selected = 0;
                self.audio.play_ui("ui_back_whoosh", 0.6);
                self.set_cursor_capture(true);
            }
            UiCommand::Quit => {
                event_loop.exit();
            }
        }
    }

    fn dispatch_ui_nav(&mut self, nav: UiNav, event_loop: &ActiveEventLoop) {
        let ctx = self.build_ui_context();
        if let Some(cmd) = self.ui.handle_nav(nav, &ctx) {
            self.execute_ui_command(cmd, event_loop);
        }
        if self.ui.is_menu_open() {
            self.game.session_mut().status = GameStatus::Paused;
            self.set_cursor_capture(false);
        }
    }

    fn build_input(&mut self, gp: GamepadFrame, dt: f32) -> PlayerInput {
        if self.ui.is_menu_open() || self.game.session().has_open_dialogue() {
            self.mouse_delta = (0.0, 0.0);
            self.scroll_delta = 0.0;
            self.mouse_left_pressed = false;
            self.mouse_right_pressed = false;
            self.one_shot_keys.clear();
            return PlayerInput::default();
        }

        let kb_fwd = (self.is_action_held(InputAction::MoveForward) as i32
            - self.is_action_held(InputAction::MoveBackward) as i32) as f32;
        let kb_right = (self.is_action_held(InputAction::MoveRight) as i32
            - self.is_action_held(InputAction::MoveLeft) as i32) as f32;

        let sens = self.input_map.mouse_sensitivity;
        let invert = if self.input_map.invert_y { -1.0 } else { 1.0 };
        let (mdx, mdy) = self.mouse_delta;
        self.mouse_delta = (0.0, 0.0);
        let zoom_d = self.scroll_delta;
        self.scroll_delta = 0.0;

        let mouse_fire = std::mem::take(&mut self.mouse_left_pressed);
        let mouse_throw = std::mem::take(&mut self.mouse_right_pressed);

        let jump = self.take_action_pressed(InputAction::Jump) || gp.jump_pressed;
        let fire = (mouse_fire
            && self
                .input_map
                .matches(InputAction::PrimaryFire, |k| k == "MouseLeft"))
            || self.take_action_pressed(InputAction::PrimaryFire)
            || gp.fire_pressed;
        let throw_prop = (mouse_throw
            && self
                .input_map
                .matches(InputAction::SecondaryThrow, |k| k == "MouseRight"))
            || self.take_action_pressed(InputAction::SecondaryThrow)
            || gp.throw_pressed;
        let toggle_flashlight =
            self.take_action_pressed(InputAction::Flashlight) || gp.flashlight_pressed;
        let interact = self.take_action_pressed(InputAction::Interact) || gp.interact_pressed;
        let drop_marker = self.take_action_pressed(InputAction::DropMarker);

        let yaw_delta = (if self.cursor_captured { mdx * sens } else { 0.0 })
            + gp.look_yaw_rate * self.input_map.gamepad_look_speed * dt;
        let pitch_delta = ((if self.cursor_captured { mdy * sens } else { 0.0 })
            + gp.look_pitch_rate * self.input_map.gamepad_look_speed * dt)
            * invert;

        PlayerInput {
            move_forward: (kb_fwd + gp.move_forward).clamp(-1.0, 1.0),
            move_right: (kb_right + gp.move_right).clamp(-1.0, 1.0),
            look_yaw_delta: yaw_delta,
            look_pitch_delta: pitch_delta,
            sprint: self.is_action_held(InputAction::Sprint) || gp.sprint,
            crouch: self.is_action_held(InputAction::Crouch) || gp.crouch,
            jump,
            fire,
            throw_prop,
            toggle_flashlight,
            interact,
            drop_marker,
            zoom_delta: zoom_d * 0.15,
            ..PlayerInput::default()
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
            ));
        let Ok(window) = event_loop.create_window(attrs) else {
            event_loop.exit();
            return;
        };
        let window = Arc::new(window);

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: self.opts.backend.to_wgpu_backends(),
            flags: wgpu::InstanceFlags::default(),
            memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
            backend_options: wgpu::BackendOptions::default(),
            display: None,
        });
        let Ok(surface) = instance.create_surface(Arc::clone(&window)) else {
            event_loop.exit();
            return;
        };
        let Ok(adapter) = pollster::block_on(instance.request_adapter(
            &wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            },
        )) else {
            event_loop.exit();
            return;
        };
        let info = adapter.get_info();
        let limits = wgpu::Limits::default().using_resolution(adapter.limits());
        let Ok((device, queue)) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("manifold-window-device"),
                required_features: wgpu::Features::empty(),
                required_limits: limits,
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
                memory_hints: wgpu::MemoryHints::Performance,
                trace: wgpu::Trace::Off,
            },
        )) else {
            event_loop.exit();
            return;
        };

        let phys = window.inner_size();
        let w = phys.width.max(1);
        let h = phys.height.max(1);
        let Some(mut surface_config) = surface.get_default_config(&adapter, w, h) else {
            event_loop.exit();
            return;
        };
        surface_config.present_mode = wgpu::PresentMode::AutoVsync;
        surface.configure(&device, &surface_config);

        let mut rcfg = self.opts.render_config;
        rcfg.output_size = (w, h);
        let mut renderer = Renderer::new(&device, &queue, &info, surface_config.format, rcfg);
        upload_session_assets(&mut renderer, &device, &queue, self.game.session());
        self.uploaded_generation = self.game.world_generation();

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
                self.held_keys.clear();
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
                button: MouseButton::Left,
                ..
            } => {
                self.ui.handle_pointer_up();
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
                        if let Some(cmd) = self.ui.handle_pointer_down(
                            self.cursor_pos.0,
                            self.cursor_pos.1,
                            w,
                            h,
                            &ctx,
                        ) {
                            self.execute_ui_command(cmd, event_loop);
                        }
                        if self.ui.is_menu_open() {
                            self.game.session_mut().status = GameStatus::Paused;
                            self.set_cursor_capture(false);
                        }
                    }
                } else if !self.cursor_captured {
                    self.set_cursor_capture(true);
                    if self.game.session().status == GameStatus::Paused {
                        self.game.session_mut().status = GameStatus::Playing;
                    }
                } else {
                    match button {
                        MouseButton::Left => self.mouse_left_pressed = true,
                        MouseButton::Right => self.mouse_right_pressed = true,
                        _ => {}
                    }
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let y = match delta {
                    MouseScrollDelta::LineDelta(_, ly) => ly,
                    MouseScrollDelta::PixelDelta(pos) => (pos.y as f32) / 40.0,
                };
                self.scroll_delta += y;
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(code) = event.physical_key {
                    if event.state == ElementState::Pressed {
                        if !event.repeat {
                            if self.key_matches_action(code, InputAction::Pause) {
                                if self.ui.is_menu_open() {
                                    self.dispatch_ui_nav(UiNav::Back, event_loop);
                                } else {
                                    self.dispatch_ui_nav(UiNav::TogglePause, event_loop);
                                }
                            } else if code == KeyCode::Tab {
                                self.dispatch_ui_nav(UiNav::ToggleCodex, event_loop);
                            } else if self.ui.is_menu_open() {
                                match code {
                                    KeyCode::ArrowUp | KeyCode::KeyW => {
                                        self.dispatch_ui_nav(UiNav::Up, event_loop);
                                    }
                                    KeyCode::ArrowDown | KeyCode::KeyS => {
                                        self.dispatch_ui_nav(UiNav::Down, event_loop);
                                    }
                                    KeyCode::ArrowLeft | KeyCode::KeyA => {
                                        self.dispatch_ui_nav(UiNav::Left, event_loop);
                                    }
                                    KeyCode::ArrowRight | KeyCode::KeyD => {
                                        self.dispatch_ui_nav(UiNav::Right, event_loop);
                                    }
                                    KeyCode::Enter | KeyCode::Space => {
                                        self.dispatch_ui_nav(UiNav::Confirm, event_loop);
                                    }
                                    KeyCode::Backspace => {
                                        self.dispatch_ui_nav(UiNav::Back, event_loop);
                                    }
                                    _ => {}
                                }
                            } else if self.game.session().has_open_dialogue() {
                                match code {
                                    KeyCode::Digit1 => {
                                        let ctx = self.build_ui_context();
                                        if let Some(cmd) = self.ui.handle_dialogue_key(0, &ctx) {
                                            self.execute_ui_command(cmd, event_loop);
                                        }
                                    }
                                    KeyCode::Digit2 => {
                                        let ctx = self.build_ui_context();
                                        if let Some(cmd) = self.ui.handle_dialogue_key(1, &ctx) {
                                            self.execute_ui_command(cmd, event_loop);
                                        }
                                    }
                                    KeyCode::Digit3 => {
                                        let ctx = self.build_ui_context();
                                        if let Some(cmd) = self.ui.handle_dialogue_key(2, &ctx) {
                                            self.execute_ui_command(cmd, event_loop);
                                        }
                                    }
                                    KeyCode::Digit4 => {
                                        let ctx = self.build_ui_context();
                                        if let Some(cmd) = self.ui.handle_dialogue_key(3, &ctx) {
                                            self.execute_ui_command(cmd, event_loop);
                                        }
                                    }
                                    KeyCode::ArrowUp | KeyCode::KeyW => {
                                        self.dispatch_ui_nav(UiNav::Up, event_loop);
                                    }
                                    KeyCode::ArrowDown | KeyCode::KeyS => {
                                        self.dispatch_ui_nav(UiNav::Down, event_loop);
                                    }
                                    KeyCode::Enter | KeyCode::KeyE | KeyCode::Space => {
                                        self.dispatch_ui_nav(UiNav::Confirm, event_loop);
                                    }
                                    _ => {}
                                }
                            } else if code == KeyCode::F11 {
                                if let Some(gpu) = &self.gpu {
                                    let next = if gpu.window.fullscreen().is_some() {
                                        None
                                    } else {
                                        Some(Fullscreen::Borderless(None))
                                    };
                                    gpu.window.set_fullscreen(next);
                                }
                            } else if code == KeyCode::F1 {
                                self.execute_ui_command(UiCommand::CycleDebugView, event_loop);
                            } else if code == KeyCode::F2 {
                                self.execute_ui_command(UiCommand::CycleRayQuality, event_loop);
                            } else if code == KeyCode::F3 {
                                self.execute_ui_command(UiCommand::CycleUpscaler, event_loop);
                            } else if code == KeyCode::F4 {
                                self.execute_ui_command(UiCommand::CyclePreset, event_loop);
                            } else if self.key_matches_action(code, InputAction::QuickSave) {
                                self.execute_ui_command(UiCommand::SaveCheckpoint, event_loop);
                            } else if self.key_matches_action(code, InputAction::NextLevel) {
                                if let Some(mgr) = self.game.level_manager_mut() {
                                    let _ = mgr.load_next_level();
                                }
                            } else if self.key_matches_action(code, InputAction::PrevLevel) {
                                if let Some(mgr) = self.game.level_manager_mut() {
                                    let _ = mgr.load_prev_level();
                                }
                            } else if self.key_matches_action(code, InputAction::HotReload) {
                                if let Some(mgr) = self.game.level_manager_mut() {
                                    let _ = mgr.reload_current_level();
                                }
                            } else if self.key_matches_action(code, InputAction::QuickLoad) {
                                self.execute_ui_command(UiCommand::RestoreCheckpoint, event_loop);
                            } else if self.key_matches_action(code, InputAction::MuteMusic) {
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
                            } else {
                                self.one_shot_keys.insert(code);
                            }
                        }
                        self.held_keys.insert(code);
                    } else {
                        self.held_keys.remove(&code);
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
                if self.game.session().has_open_dialogue() && self.cursor_captured {
                    self.set_cursor_capture(false);
                }

                let gp = self.gamepad.poll(self.input_map.gamepad_deadzone);
                if gp.pause_pressed {
                    self.dispatch_ui_nav(UiNav::TogglePause, event_loop);
                } else if self.ui.is_menu_open() {
                    if gp.menu_up {
                        self.dispatch_ui_nav(UiNav::Up, event_loop);
                    }
                    if gp.menu_down {
                        self.dispatch_ui_nav(UiNav::Down, event_loop);
                    }
                    if gp.menu_left {
                        self.dispatch_ui_nav(UiNav::Left, event_loop);
                    }
                    if gp.menu_right {
                        self.dispatch_ui_nav(UiNav::Right, event_loop);
                    }
                    if gp.menu_confirm {
                        self.dispatch_ui_nav(UiNav::Confirm, event_loop);
                    }
                    if gp.menu_back {
                        self.dispatch_ui_nav(UiNav::Back, event_loop);
                    }
                }

                let input = self.build_input(gp, dt);
                let step_out = self.game.session_mut().step(&input, dt);
                self.game.on_tick(&step_out.events, dt);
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
                    for &cid in &step_out.dirty_cells {
                        let idx = cid as usize;
                        if idx < self.game.session().gpu_cells.len() {
                            let cell_slice = &self.game.session().gpu_cells[idx..idx + 1];
                            gpu.renderer
                                .update_cells_subrange(&gpu.queue, idx, cell_slice);
                        }
                    }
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
                    let ui_rgba = self.ui.render_rgba(&ui_ctx, out_sz.0, out_sz.1);
                    let show_ui = gpu.renderer.config.debug_view == DebugView::None
                        || self.ui.is_menu_open();
                    let scene = FrameScene {
                        world: Some(&sess.world),
                        camera: sess.player.camera(&sess.world),
                        flashlight: sess.flashlight_state(),
                        sprites: &sprites,
                        meshes: Some(&meshes),
                        dynamic_lights: &dyn_lights,
                        sky: sess.world.meta.sky,
                        fog_color: sess.world.meta.fog_color,
                        fog_density: sess.world.meta.fog_density,
                        light_color: sess.world.meta.light_color,
                        time_secs: sess.elapsed_secs,
                        post: sess.post,
                        hud: Some(&sess.hud),
                        hud_overlay_rgba: if show_ui { Some(&ui_rgba) } else { None },
                        reset_history: level_switched,
                    };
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
