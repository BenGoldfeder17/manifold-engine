//! # Manifold UI (`manifold-ui`)
//!
//! Pure-Rust glassmorphic HUD, interactive mouse+keyboard+gamepad menu suite, branching NPC
//! dialogue overlay, live portal-aware radar minimap, Quest & NPC Codex, Level Manager browser,
//! Audio Center / Ray-Tracing Settings with visual draggable sliders, and Engine Asset Inspector.
//!
//! Rendered directly into Manifold Engine's GPU RGBA8 overlay pass with zero external UI crates.

#![forbid(unsafe_code)]

pub mod canvas;

use crate::canvas::{UiCanvas, truncate_text_px, wrap_text_px};
use manifold_audio::AudioBus;
use manifold_core::view::{GameStatus, HudPanels, PostProfile, StatusText};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum UiScreen {
    #[default]
    InGame,
    PauseMenu,
    Codex,
    LevelSelect,
    Settings,
    Controls,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UiNav {
    Up,
    Down,
    Left,
    Right,
    Confirm,
    Back,
    TogglePause,
    ToggleCodex,
}

/// High-level action emitted by [`UiController`] when the user confirms, clicks, or adjusts UI.
#[derive(Clone, Debug, PartialEq)]
pub enum UiCommand {
    Resume,
    SaveCheckpoint,
    RestoreCheckpoint,
    LoadLevel(String),
    NextLevel,
    SetBusVolume { bus: AudioBus, volume: f32 },
    CycleRayQuality,
    CycleUpscaler,
    CyclePreset,
    CycleDebugView,
    CyclePostProfile,
    ToggleMinimap,
    ToggleTelemetry,
    SelectDialogueChoice(usize),
    DismissDialogue,
    Quit,
}

/// Summary row passed from `LevelManager` into the Level Select browser.
#[derive(Clone, Debug, PartialEq)]
pub struct UiLevelItem {
    pub id: String,
    pub title: String,
    pub mode_label: String,
    pub is_current: bool,
}

/// One selectable choice inside a live branching NPC dialogue panel.
#[derive(Clone, Debug, PartialEq)]
pub struct UiDialogueChoice {
    pub label: String,
    pub locked: bool,
    pub requirement_hint: Option<String>,
    pub tag_hint: Option<String>,
}

/// Complete view model for an active interactive NPC dialogue overlay.
#[derive(Clone, Debug, PartialEq)]
pub struct UiDialogueView {
    pub npc_id: String,
    pub speaker_name: String,
    pub speaker_title: String,
    pub faction: String,
    pub role_label: String,
    pub disposition_label: String,
    pub disposition_color: [u8; 3],
    pub portrait_color: [u8; 3],
    pub body: String,
    pub choices: Vec<UiDialogueChoice>,
    pub selected_choice: usize,
}

/// Floating contextual interaction prompt pill displayed near screen bottom-center.
#[derive(Clone, Debug, PartialEq)]
pub struct UiInteractPrompt {
    pub key_hint: String,
    pub label: String,
    pub subtitle: String,
    pub accent: [u8; 3],
}

impl UiInteractPrompt {
    /// The accent colour the engine's own actor prompts use (a warm yellow).
    pub const DEFAULT_ACCENT: [u8; 3] = [252, 212, 92];

    /// A prompt reading `[key_hint] label` (for example `new("E", "Chop Pine")`), with no
    /// subtitle and [`UiInteractPrompt::DEFAULT_ACCENT`]. `key_hint` is free text (`"F"`,
    /// `"HOLD E"`); the HUD only displays it.
    pub fn new(key_hint: impl Into<String>, label: impl Into<String>) -> Self {
        Self { key_hint: key_hint.into(), label: label.into(), subtitle: String::new(), accent: Self::DEFAULT_ACCENT }
    }

    /// This prompt with the small line under the label set (the engine shows an actor's tag or
    /// an NPC's title there).
    pub fn with_subtitle(mut self, subtitle: impl Into<String>) -> Self {
        self.subtitle = subtitle.into();
        self
    }

    /// This prompt with its accent colour (sRGB bytes) set.
    pub fn with_accent(mut self, accent: [u8; 3]) -> Self {
        self.accent = accent;
        self
    }
}

/// Summary of an active NPC in the current level for the Quest & NPC Codex.
#[derive(Clone, Debug, PartialEq)]
pub struct UiNpcSummary {
    pub id: String,
    pub name: String,
    pub title: String,
    pub faction: String,
    pub role_label: String,
    pub disposition_label: String,
    pub disposition_color: [u8; 3],
    pub portrait_color: [u8; 3],
    pub behavior_label: String,
    pub distance_cells: Option<f32>,
    pub talked: bool,
    pub has_quest: bool,
}

/// Summary of an active or completed quest for the Quest Journal & HUD tracker.
#[derive(Clone, Debug, PartialEq)]
pub struct UiQuestSummary {
    pub id: String,
    pub title: String,
    pub objective: String,
    pub completed: bool,
    pub reward_item: Option<String>,
}

/// One unfolded world cell tile drawn in the live top-right portal-aware radar minimap.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UiMinimapCell {
    pub dx: f32,
    pub dy: f32,
    pub is_exit: bool,
    pub is_open_sky: bool,
}

/// One NPC, ally, quest giver, or hostile blip drawn on the top-right radar minimap.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UiMinimapDot {
    pub dx: f32,
    pub dy: f32,
    pub color: [u8; 3],
    pub is_quest: bool,
}

/// Compact local unfolded topology snapshot around the player for the HUD minimap.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct UiMinimapSnapshot {
    pub cells: Vec<UiMinimapCell>,
    pub dots: Vec<UiMinimapDot>,
    pub player_yaw: f32,
    pub mirrored: bool,
}

/// Runtime Engine & Asset Library statistics displayed in the Controls / Inspector screen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UiAssetStats {
    pub meshes: usize,
    pub materials: usize,
    pub audio_clips: usize,
    pub npcs_in_level: usize,
    pub active_actors: usize,
    pub cells: usize,
}

impl Default for UiAssetStats {
    fn default() -> Self {
        Self { meshes: 100, materials: 64, audio_clips: 48, npcs_in_level: 0, active_actors: 0, cells: 0 }
    }
}

/// Snapshot of Audio Center & Renderer settings rendered in [`UiScreen::Settings`].
#[derive(Clone, Debug, PartialEq)]
pub struct UiSettingsSnapshot {
    pub bus_volumes: [f32; 5],
    pub ray_quality_label: String,
    pub upscaler_label: String,
    pub preset_label: String,
    pub debug_view_label: String,
    pub post_profile_label: String,
    pub show_minimap: bool,
    pub show_telemetry: bool,
}

impl Default for UiSettingsSnapshot {
    fn default() -> Self {
        Self {
            bus_volumes: [0.82, 0.62, 0.55, 0.88, 0.85],
            ray_quality_label: "High".into(),
            upscaler_label: "Auto (TSR+RCAS)".into(),
            preset_label: "Quality".into(),
            debug_view_label: "None".into(),
            post_profile_label: "CleanModern".into(),
            show_minimap: true,
            show_telemetry: true,
        }
    }
}

/// Screen corner, edge or centre that a game-defined HUD element is placed against.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UiAnchor {
    TopLeft,
    #[default]
    TopCenter,
    TopRight,
    CenterLeft,
    Center,
    CenterRight,
    BottomLeft,
    BottomCenter,
    BottomRight,
}

/// A HUD element that a game adds on top of the built-in HUD.
///
/// Games push these into `GameSession::hud_custom` (usually from `ManifoldGame::on_tick`); the
/// list is drawn every frame until the game changes it. `offset` and `width` are in the UI's
/// layout units (pixels at a 720-pixel-high window, scaled with the window): `offset` moves the
/// element from its anchor, `+x` right and `+y` down. Elements are drawn in list order, under
/// menus and dialogue.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum UiCustomElement {
    /// One line of text.
    Label {
        anchor: UiAnchor,
        offset: [f32; 2],
        text: String,
        color: [u8; 3],
        /// Text size multiplier (`1.0` = normal HUD text).
        scale: f32,
    },
    /// A labelled progress bar, such as a boss health bar. `fraction` is clamped to `0..=1`.
    Bar { anchor: UiAnchor, offset: [f32; 2], width: f32, label: String, fraction: f32, color: [u8; 3] },
    /// A caption with a value beside it, such as a score or a wave number.
    Counter { anchor: UiAnchor, offset: [f32; 2], label: String, value: String, color: [u8; 3] },
    /// A large banner across the upper middle of the screen, with an optional second line.
    Banner { text: String, subtitle: String, color: [u8; 3] },
}

/// Complete gameplay telemetry rendered by [`UiController::render_rgba`].
#[derive(Clone, Debug, PartialEq)]
pub struct UiRenderContext {
    pub profile: PostProfile,
    pub game_status: GameStatus,
    pub title: String,
    pub objective: String,
    pub status_line: String,
    pub message: Option<String>,
    pub dialogue: Option<(String, String)>,
    pub dialogue_tree: Option<UiDialogueView>,
    pub nearby_prompt: Option<UiInteractPrompt>,
    pub npcs: Vec<UiNpcSummary>,
    pub quests: Vec<UiQuestSummary>,
    pub minimap: Option<UiMinimapSnapshot>,
    pub health: f32,
    pub max_health: f32,
    pub stamina: f32,
    pub battery: f32,
    /// Rounds in the equipped weapon's magazine.
    pub ammo: u32,
    /// Magazine size of the equipped weapon.
    pub max_ammo: u32,
    /// HUD name of the equipped weapon, drawn before the ammo count (`"PLASMA"`).
    pub weapon_label: String,
    /// Rounds in reserve, for weapons that reload from one (`None` hides it).
    pub reserve_ammo: Option<u32>,
    /// The reserve never runs out (shown as `INF`).
    pub reserve_infinite: bool,
    /// Progress `0..1` of the reload in progress, if any.
    pub reload_progress: Option<f32>,
    pub grounded: bool,
    pub crouched: bool,
    pub mirrored: bool,
    pub flashlight_on: bool,
    pub player_yaw: f32,
    pub hitmarker_alpha: f32,
    /// Strength `0..=1` of the hurt indicator: a red arc round the screen centre, fading with
    /// this value (0 draws nothing). Drawn whether or not the crosshair is shown.
    pub hurt_alpha: f32,
    /// Where the damage came from, as a screen angle in radians clockwise from straight ahead
    /// (0 = ahead, at the top of the ring; `PI / 2` = from the right; `PI` = from behind, at the
    /// bottom; negative = from the left). `None` (unknown source) draws a full thin ring.
    pub hurt_angle: Option<f32>,
    pub fps: f32,
    pub items: Vec<String>,
    pub active_music: Option<String>,
    pub elapsed_secs: f32,
    pub crosshair: bool,
    /// Which built-in HUD panels are drawn (`HudState::effective_panels`). All on by default.
    pub panels: HudPanels,
    /// Game Over panel text (`HudState::game_over_text`); `None` draws the built-in one.
    pub game_over_text: Option<StatusText>,
    /// Victory panel text (`HudState::victory_text`); `None` draws the built-in one.
    pub victory_text: Option<StatusText>,
    /// The session belongs to a `LevelManager` (`GameSession::has_level_manager`): the built-in
    /// Game Over / Victory subtitles mention `[F9]` / `[F6]` only when this is set.
    pub has_level_manager: bool,
    pub levels: Vec<UiLevelItem>,
    pub settings: UiSettingsSnapshot,
    pub asset_stats: UiAssetStats,
    /// Game-defined HUD elements: `GameSession::hud_custom` followed by
    /// `hud_custom_per_player[player]` (see `build_ui_context_for_player`), drawn over the built-in
    /// HUD.
    pub custom: Vec<UiCustomElement>,
}

impl Default for UiRenderContext {
    fn default() -> Self {
        Self {
            profile: PostProfile::CleanModern,
            game_status: GameStatus::Playing,
            title: "MANIFOLD ENGINE".into(),
            objective: String::new(),
            status_line: String::new(),
            message: None,
            dialogue: None,
            dialogue_tree: None,
            nearby_prompt: None,
            npcs: Vec::new(),
            quests: Vec::new(),
            minimap: None,
            health: 100.0,
            max_health: 100.0,
            stamina: 1.0,
            battery: 1.0,
            ammo: 24,
            max_ammo: 24,
            weapon_label: "PLASMA".into(),
            reserve_ammo: None,
            reserve_infinite: false,
            reload_progress: None,
            grounded: true,
            crouched: false,
            mirrored: false,
            flashlight_on: false,
            player_yaw: 0.0,
            hitmarker_alpha: 0.0,
            hurt_alpha: 0.0,
            hurt_angle: None,
            fps: 60.0,
            items: Vec::new(),
            active_music: None,
            elapsed_secs: 0.0,
            crosshair: true,
            panels: HudPanels::ALL,
            game_over_text: None,
            victory_text: None,
            has_level_manager: false,
            levels: Vec::new(),
            settings: UiSettingsSnapshot::default(),
            asset_stats: UiAssetStats::default(),
            custom: Vec::new(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Rect {
    x: i32,
    y: i32,
    w: i32,
    h: i32,
}

impl Rect {
    fn contains(&self, px: f32, py: f32) -> bool {
        px >= self.x as f32 && py >= self.y as f32 && px <= (self.x + self.w) as f32 && py <= (self.y + self.h) as f32
    }

    /// The bounding rectangle of both, or the one that exists.
    fn union_of(a: Option<Rect>, b: Option<Rect>) -> Option<Rect> {
        match (a, b) {
            (Some(a), Some(b)) => {
                let (x0, y0) = (a.x.min(b.x), a.y.min(b.y));
                let (x1, y1) = ((a.x + a.w).max(b.x + b.w), (a.y + a.h).max(b.y + b.h));
                Some(Rect { x: x0, y: y0, w: x1 - x0, h: y1 - y0 })
            }
            (a, b) => a.or(b),
        }
    }
}

/// Interactive keyboard/gamepad/mouse UI state machine and RGBA8 glassmorphic overlay painter.
#[derive(Clone, Debug, Default)]
pub struct UiController {
    pub screen: UiScreen,
    pub selected: usize,
    /// `0` = Quests & Inventory, `1` = NPC Directory inside [`UiScreen::Codex`].
    pub codex_tab: usize,
    /// Currently selected / hovered choice index inside an active branching NPC dialogue.
    pub dialogue_selected: usize,
    /// Rows shown on the Controls screen: `(binding names, action)`, filled by the app from the
    /// loaded `controls.toml`. When empty, the default key list is shown.
    pub control_rows: Vec<(String, String)>,
    /// First visible row of the Level Manager list.
    level_scroll: usize,
    /// First visible item of the current Codex tab (quests, or NPC cards two per row).
    codex_scroll: usize,
    dragging_slider: Option<(usize, i32, i32)>,
    overlay_cache: Option<OverlayCache>,
    overlay_redraws: u64,
    overlay_partial_redraws: u64,
}

/// Last overlay drawn by [`UiController::render_rgba_cached`] and what it was drawn from. The
/// rectangles of its regions are measured again from `ctx` when needed.
#[derive(Clone, Debug)]
struct OverlayCache {
    ctx: UiRenderContext,
    ui: OverlayUiState,
    w: u32,
    h: u32,
    rgba: Vec<u8>,
    /// Number of changes so far ([`UiController::overlay_revision`]).
    revision: u64,
    /// Rectangles changed by the last change, `None` = everything.
    dirty: Option<Vec<[u32; 4]>>,
}

/// The [`UiController`] state the overlay is drawn from, besides the context and the size.
#[derive(Clone, Debug)]
struct OverlayUiState {
    screen: UiScreen,
    selected: usize,
    codex_tab: usize,
    codex_scroll: usize,
    dialogue_selected: usize,
    level_scroll: usize,
    control_rows: Vec<(String, String)>,
}

/// Rows of the Level Manager list visible at once; longer playlists scroll.
const LEVEL_ROWS_VISIBLE: usize = 10;

impl UiController {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_menu_open(&self) -> bool {
        self.screen != UiScreen::InGame
    }

    pub fn open_pause(&mut self) {
        self.screen = UiScreen::PauseMenu;
        self.selected = 0;
        self.dragging_slider = None;
    }

    pub fn open_codex(&mut self) {
        self.screen = UiScreen::Codex;
        self.selected = 0;
        self.codex_scroll = 0;
        self.dragging_slider = None;
    }

    pub fn close_menu(&mut self) {
        self.screen = UiScreen::InGame;
        self.selected = 0;
        self.codex_scroll = 0;
        self.dragging_slider = None;
    }

    pub fn toggle_codex(&mut self) {
        if self.screen == UiScreen::Codex {
            self.close_menu();
        } else {
            self.open_codex();
        }
    }

    /// Handle number keys `1..=4` (0-indexed `0..=3`) when an interactive NPC dialogue is active.
    pub fn handle_dialogue_key(&mut self, choice_idx: usize, ctx: &UiRenderContext) -> Option<UiCommand> {
        if self.screen != UiScreen::InGame {
            return None;
        }
        let tree = ctx.dialogue_tree.as_ref()?;
        if choice_idx < tree.choices.len() {
            self.dialogue_selected = choice_idx;
            return Some(UiCommand::SelectDialogueChoice(choice_idx));
        }
        None
    }

    /// Process a UI navigation input and return an optional [`UiCommand`] to execute.
    pub fn handle_nav(&mut self, nav: UiNav, ctx: &UiRenderContext) -> Option<UiCommand> {
        let cmd = self.handle_nav_inner(nav, ctx);
        match self.screen {
            UiScreen::LevelSelect => self.keep_level_visible(ctx.levels.len()),
            UiScreen::Codex => self.keep_codex_visible(ctx),
            _ => {}
        }
        cmd
    }

    /// Mouse wheel over an open menu: `lines > 0` (wheel up) moves the selection up in the
    /// scrolling lists (Codex, Level Manager), one item per line.
    pub fn handle_scroll(&mut self, lines: f32, ctx: &UiRenderContext) {
        if !matches!(self.screen, UiScreen::Codex | UiScreen::LevelSelect) || !lines.is_finite() {
            return;
        }
        let steps = lines.round().clamp(-50.0, 50.0) as i32;
        let count = self.item_count(ctx).max(1);
        let sel = (self.selected as i32 - steps).clamp(0, count as i32 - 1);
        self.selected = sel as usize;
        match self.screen {
            UiScreen::LevelSelect => self.keep_level_visible(ctx.levels.len()),
            _ => self.keep_codex_visible(ctx),
        }
    }

    /// Number of items in the open Codex tab.
    fn codex_len(&self, ctx: &UiRenderContext) -> usize {
        if self.codex_tab == 0 { ctx.quests.len() } else { ctx.npcs.len() }
    }

    /// Scroll the open Codex tab so the selected quest or NPC card is visible.
    fn keep_codex_visible(&mut self, ctx: &UiRenderContext) {
        let (visible, per_row) = codex_window(self.codex_tab);
        let count = self.codex_len(ctx);
        self.selected = self.selected.min(count.saturating_sub(1));
        if count <= visible {
            self.codex_scroll = 0;
            return;
        }
        let rows_visible = visible / per_row;
        let total_rows = count.div_ceil(per_row);
        let sel_row = self.selected / per_row;
        let mut first = self.codex_scroll / per_row;
        if sel_row < first {
            first = sel_row;
        } else if sel_row >= first + rows_visible {
            first = sel_row + 1 - rows_visible;
        }
        first = first.min(total_rows - rows_visible);
        self.codex_scroll = first * per_row;
    }

    fn handle_nav_inner(&mut self, nav: UiNav, ctx: &UiRenderContext) -> Option<UiCommand> {
        if nav == UiNav::ToggleCodex {
            if self.screen == UiScreen::Codex {
                self.close_menu();
                return Some(UiCommand::Resume);
            } else {
                self.open_codex();
                return None;
            }
        }

        if nav == UiNav::TogglePause {
            if self.screen == UiScreen::InGame {
                if ctx.dialogue_tree.is_some() || ctx.dialogue.is_some() {
                    return Some(UiCommand::DismissDialogue);
                }
                self.open_pause();
                return None;
            } else {
                self.close_menu();
                return Some(UiCommand::Resume);
            }
        }

        if self.screen == UiScreen::InGame {
            if let Some(tree) = &ctx.dialogue_tree {
                let n = tree.choices.len();
                match nav {
                    UiNav::Up if n > 0 => {
                        self.dialogue_selected =
                            if self.dialogue_selected == 0 { n - 1 } else { self.dialogue_selected - 1 };
                        return None;
                    }
                    UiNav::Down if n > 0 => {
                        self.dialogue_selected = (self.dialogue_selected + 1) % n;
                        return None;
                    }
                    UiNav::Confirm => {
                        if n > 0 {
                            let idx = self.dialogue_selected.min(n - 1);
                            return Some(UiCommand::SelectDialogueChoice(idx));
                        }
                        return Some(UiCommand::DismissDialogue);
                    }
                    UiNav::Back => return Some(UiCommand::DismissDialogue),
                    _ => return None,
                }
            }
            if ctx.dialogue.is_some() && matches!(nav, UiNav::Confirm | UiNav::Back) {
                return Some(UiCommand::DismissDialogue);
            }
            return None;
        }

        let count = self.item_count(ctx).max(1);
        match nav {
            UiNav::Up => {
                self.selected = if self.selected == 0 { count - 1 } else { self.selected - 1 };
                None
            }
            UiNav::Down => {
                self.selected = (self.selected + 1) % count;
                None
            }
            UiNav::Back => match self.screen {
                UiScreen::PauseMenu => {
                    self.close_menu();
                    Some(UiCommand::Resume)
                }
                UiScreen::Codex => {
                    self.close_menu();
                    Some(UiCommand::Resume)
                }
                UiScreen::LevelSelect | UiScreen::Settings | UiScreen::Controls => {
                    self.screen = UiScreen::PauseMenu;
                    self.selected = 0;
                    None
                }
                UiScreen::InGame => None,
            },
            UiNav::Left | UiNav::Right => match self.screen {
                UiScreen::Settings => {
                    let delta = if nav == UiNav::Right { 0.10 } else { -0.10 };
                    self.adjust_setting(self.selected, delta, &ctx.settings)
                }
                UiScreen::Codex => {
                    self.codex_tab = 1 - self.codex_tab.min(1);
                    self.selected = 0;
                    None
                }
                _ => None,
            },
            UiNav::Confirm => match self.screen {
                UiScreen::PauseMenu => match self.selected {
                    0 => {
                        self.close_menu();
                        Some(UiCommand::Resume)
                    }
                    1 => {
                        self.screen = UiScreen::Codex;
                        self.selected = 0;
                        None
                    }
                    2 => {
                        self.screen = UiScreen::LevelSelect;
                        self.selected = ctx.levels.iter().position(|l| l.is_current).unwrap_or(0);
                        None
                    }
                    3 => {
                        self.screen = UiScreen::Settings;
                        self.selected = 0;
                        None
                    }
                    4 => {
                        self.screen = UiScreen::Controls;
                        self.selected = 0;
                        None
                    }
                    5 => {
                        self.close_menu();
                        Some(UiCommand::SaveCheckpoint)
                    }
                    6 => {
                        self.close_menu();
                        Some(UiCommand::RestoreCheckpoint)
                    }
                    _ => Some(UiCommand::Quit),
                },
                UiScreen::Codex => {
                    self.codex_tab = 1 - self.codex_tab.min(1);
                    self.selected = 0;
                    None
                }
                UiScreen::LevelSelect => {
                    if let Some(item) = ctx.levels.get(self.selected) {
                        let id = item.id.clone();
                        self.close_menu();
                        Some(UiCommand::LoadLevel(id))
                    } else {
                        self.screen = UiScreen::PauseMenu;
                        self.selected = 0;
                        None
                    }
                }
                UiScreen::Settings => {
                    if self.selected == 12 {
                        self.screen = UiScreen::PauseMenu;
                        self.selected = 0;
                        None
                    } else {
                        self.adjust_setting(self.selected, 0.10, &ctx.settings)
                    }
                }
                UiScreen::Controls => {
                    self.screen = UiScreen::PauseMenu;
                    self.selected = 0;
                    None
                }
                UiScreen::InGame => None,
            },
            UiNav::TogglePause | UiNav::ToggleCodex => None,
        }
    }

    /// Update mouse hover highlights or active Audio Center slider dragging.
    pub fn handle_pointer_move(
        &mut self,
        px: f32,
        py: f32,
        w: u32,
        h: u32,
        ctx: &UiRenderContext,
    ) -> Option<UiCommand> {
        if let Some((row, track_x, track_w)) = self.dragging_slider
            && row < 5
            && track_w > 4
        {
            let frac = ((px - track_x as f32) / track_w as f32).clamp(0.0, 1.0);
            let vol = (frac * 1.5).clamp(0.0, 1.5);
            return Some(UiCommand::SetBusVolume { bus: AudioBus::ALL[row], volume: vol });
        }

        let s = ui_scale(h);
        match self.screen {
            UiScreen::InGame => {
                if let Some(tree) = &ctx.dialogue_tree {
                    let layout = dialogue_layout(w as i32, h as i32, s, tree);
                    for (idx, r) in layout.choice_rects.iter().enumerate() {
                        if r.contains(px, py) {
                            self.dialogue_selected = idx;
                            break;
                        }
                    }
                }
            }
            UiScreen::PauseMenu => {
                let rects = pause_button_rects(w as i32, h as i32, s);
                for (i, r) in rects.iter().enumerate() {
                    if r.contains(px, py) {
                        self.selected = i;
                        break;
                    }
                }
            }
            UiScreen::LevelSelect => {
                let rects = level_row_rects(w as i32, h as i32, s, ctx.levels.len(), self.level_scroll);
                for (i, r) in rects {
                    if r.contains(px, py) {
                        self.selected = i;
                        break;
                    }
                }
            }
            UiScreen::Settings => {
                let layout = settings_layout(w as i32, h as i32, s);
                for (i, r) in layout.row_rects.iter().enumerate() {
                    if r.contains(px, py) {
                        self.selected = i;
                        break;
                    }
                }
            }
            UiScreen::Codex => {
                let count = self.codex_len(ctx);
                let rects = codex_item_rects(w as i32, h as i32, s, self.codex_tab, count, self.codex_scroll);
                if let Some((i, _)) = rects.into_iter().find(|(_, r)| r.contains(px, py)) {
                    self.selected = i;
                }
            }
            UiScreen::Controls => {}
        }
        None
    }

    /// Scroll the Level Manager list so the selected row is visible.
    fn keep_level_visible(&mut self, count: usize) {
        if count <= LEVEL_ROWS_VISIBLE {
            self.level_scroll = 0;
            return;
        }
        if self.selected < self.level_scroll {
            self.level_scroll = self.selected;
        } else if self.selected >= self.level_scroll + LEVEL_ROWS_VISIBLE {
            self.level_scroll = self.selected + 1 - LEVEL_ROWS_VISIBLE;
        }
        self.level_scroll = self.level_scroll.min(count - LEVEL_ROWS_VISIBLE);
    }

    /// Process left mouse click on interactive buttons, dialogue choices, codex tabs, or volume sliders.
    pub fn handle_pointer_down(
        &mut self,
        px: f32,
        py: f32,
        w: u32,
        h: u32,
        ctx: &UiRenderContext,
    ) -> Option<UiCommand> {
        let s = ui_scale(h);
        match self.screen {
            UiScreen::InGame => {
                if let Some(tree) = &ctx.dialogue_tree {
                    let layout = dialogue_layout(w as i32, h as i32, s, tree);
                    for (idx, r) in layout.choice_rects.iter().enumerate() {
                        if r.contains(px, py) {
                            self.dialogue_selected = idx;
                            return Some(UiCommand::SelectDialogueChoice(idx));
                        }
                    }
                    if layout.close_rect.contains(px, py) || (tree.choices.is_empty() && layout.panel.contains(px, py))
                    {
                        return Some(UiCommand::DismissDialogue);
                    }
                } else if ctx.dialogue.is_some() {
                    return Some(UiCommand::DismissDialogue);
                }
                None
            }
            UiScreen::PauseMenu => {
                let rects = pause_button_rects(w as i32, h as i32, s);
                for (i, r) in rects.iter().enumerate() {
                    if r.contains(px, py) {
                        self.selected = i;
                        return self.handle_nav(UiNav::Confirm, ctx);
                    }
                }
                None
            }
            UiScreen::Codex => {
                let tabs = codex_tab_rects(w as i32, h as i32, s);
                for (tab, rect) in tabs.iter().enumerate().take(2) {
                    if rect.contains(px, py) {
                        if self.codex_tab != tab {
                            self.codex_tab = tab;
                            self.selected = 0;
                            self.codex_scroll = 0;
                        }
                        return None;
                    }
                }
                if tabs[2].contains(px, py) {
                    self.close_menu();
                    return Some(UiCommand::Resume);
                }
                None
            }
            UiScreen::LevelSelect => {
                let rects = level_row_rects(w as i32, h as i32, s, ctx.levels.len(), self.level_scroll);
                for (i, r) in rects {
                    if r.contains(px, py) {
                        self.selected = i;
                        return self.handle_nav(UiNav::Confirm, ctx);
                    }
                }
                let back = level_back_rect(w as i32, h as i32, s, ctx.levels.len());
                if back.contains(px, py) {
                    return self.handle_nav(UiNav::Back, ctx);
                }
                None
            }
            UiScreen::Settings => {
                let layout = settings_layout(w as i32, h as i32, s);
                for (i, r) in layout.row_rects.iter().enumerate() {
                    if r.contains(px, py) {
                        self.selected = i;
                        if i < 5 {
                            // Only a press on the slider track (or its knob just past either end)
                            // sets the volume; a click on the row's label or value just selects it.
                            let track = layout.slider_tracks[i];
                            let grab = 6 * s;
                            let on_track = px >= (track.x - grab) as f32 && px <= (track.x + track.w + grab) as f32;
                            if !on_track {
                                return None;
                            }
                            self.dragging_slider = Some((i, track.x, track.w));
                            let frac = ((px - track.x as f32) / track.w.max(1) as f32).clamp(0.0, 1.0);
                            return Some(UiCommand::SetBusVolume {
                                bus: AudioBus::ALL[i],
                                volume: (frac * 1.5).clamp(0.0, 1.5),
                            });
                        }
                        return self.handle_nav(UiNav::Confirm, ctx);
                    }
                }
                None
            }
            UiScreen::Controls => {
                self.screen = UiScreen::PauseMenu;
                self.selected = 0;
                None
            }
        }
    }

    pub fn handle_pointer_up(&mut self) {
        self.dragging_slider = None;
    }

    fn item_count(&self, ctx: &UiRenderContext) -> usize {
        match self.screen {
            UiScreen::InGame => 0,
            UiScreen::PauseMenu => 8,
            UiScreen::Codex => self.codex_len(ctx).max(1),
            UiScreen::LevelSelect => ctx.levels.len().max(1),
            UiScreen::Settings => 13,
            UiScreen::Controls => 1,
        }
    }

    fn adjust_setting(&self, row: usize, delta: f32, s: &UiSettingsSnapshot) -> Option<UiCommand> {
        match row {
            0..=4 => {
                let bus = AudioBus::ALL[row];
                let vol = (s.bus_volumes[row] + delta).clamp(0.0, 1.5);
                Some(UiCommand::SetBusVolume { bus, volume: vol })
            }
            5 => Some(UiCommand::CycleRayQuality),
            6 => Some(UiCommand::CycleUpscaler),
            7 => Some(UiCommand::CyclePreset),
            8 => Some(UiCommand::CycleDebugView),
            9 => Some(UiCommand::CyclePostProfile),
            10 => Some(UiCommand::ToggleMinimap),
            11 => Some(UiCommand::ToggleTelemetry),
            _ => None,
        }
    }

    /// Paint the complete RGBA8 HUD / Dialogue / Menu glassmorphic overlay (`w * h * 4` bytes).
    pub fn render_rgba(&self, ctx: &UiRenderContext, w: u32, h: u32) -> Vec<u8> {
        let mut c = UiCanvas::new(w, h);
        if w < 160 || h < 120 {
            return c.rgba;
        }
        self.draw_all(&mut c, ctx, ui_scale(h));
        c.rgba
    }

    /// The whole overlay drawing sequence of [`UiController::render_rgba`]: HUD, game elements,
    /// prompt or dialogue, status panel, menu veil and menu. Under a clip it redraws exactly the
    /// clipped pixels of a full render.
    fn draw_all(&self, c: &mut UiCanvas, ctx: &UiRenderContext, s: i32) {
        let (w, h) = (c.width, c.height);

        // 1. In-Game Glassmorphic HUD (Compass, Objective Card, Live Minimap, Reticle, Vitals, Plasma/Quest Dock)
        draw_ingame_hud(c, ctx, s);

        // 1b. Game-defined HUD elements, over the built-in HUD and under dialogue and menus.
        for el in &ctx.custom {
            draw_custom_element(c, el, s);
        }

        // 2. Contextual Interaction Prompt OR Interactive Branching NPC Dialogue Modal
        if self.screen == UiScreen::InGame {
            if let Some(tree) = &ctx.dialogue_tree {
                let sel = self.dialogue_selected.min(tree.choices.len().saturating_sub(1));
                draw_branching_dialogue(c, tree, sel, s);
            } else if let Some((speaker, body)) = &ctx.dialogue {
                draw_simple_dialogue(c, speaker, body, s);
            } else if let Some(prompt) = &ctx.nearby_prompt
                && ctx.panels.interact_prompt
            {
                draw_interact_prompt(c, prompt, s);
            }

            // Victory or GameOver full-screen glass banner: the game's text, else the built-in one,
            // which mentions F6 / F9 only when a LevelManager handles those keys.
            if ctx.panels.status_modal && ctx.game_status == GameStatus::Victory {
                let sub = if ctx.has_level_manager {
                    "EXIT PORTAL REACHED · PRESS [F6] FOR NEXT WORLD OR [ESC] FOR MENU"
                } else {
                    "EXIT PORTAL REACHED · PRESS [ESC] FOR MENU"
                };
                let (heading, sub) = status_modal_text(&ctx.victory_text, "SECTOR CLEARED", sub);
                draw_status_modal(c, heading, sub, [52, 224, 156], s);
            } else if ctx.panels.status_modal && ctx.game_status == GameStatus::GameOver {
                let sub = if ctx.has_level_manager {
                    "OPERATOR INCAPACITATED · PRESS [F9] RESTORE CHECKPOINT OR [ESC] FOR MENU"
                } else {
                    "OPERATOR INCAPACITATED · PRESS [ESC] FOR MENU"
                };
                let (heading, sub) = status_modal_text(&ctx.game_over_text, "SIGNAL LOST", sub);
                draw_status_modal(c, heading, sub, [242, 74, 86], s);
            }
        }

        // 3. Full Interactive Modal Screens (PauseMenu, Codex, LevelSelect, Settings, Controls)
        if self.screen != UiScreen::InGame {
            // Soft obsidian gradient veil letting ray-traced lighting breathe behind the UI
            c.fill_vgrad_rect(0, 0, w as i32, h as i32, [4, 8, 16, 178], [6, 10, 18, 206]);
            match self.screen {
                UiScreen::PauseMenu => draw_pause_menu(c, ctx, self.selected, s),
                UiScreen::Codex => draw_codex_screen(c, ctx, self.codex_tab, self.selected, self.codex_scroll, s),
                UiScreen::LevelSelect => draw_level_select(c, ctx, self.selected, self.level_scroll, s),
                UiScreen::Settings => draw_settings_menu(c, &ctx.settings, self.selected, s),
                UiScreen::Controls => draw_controls_inspector(c, ctx, &self.control_rows, s),
                UiScreen::InGame => {}
            }
        }
    }

    /// Like [`UiController::render_rgba`], but keeps the overlay between calls and redraws only
    /// what changed since the last call (the result is always byte-identical to
    /// [`UiController::render_rgba`]):
    ///
    /// - nothing, when nothing that is drawn changed: `status_line` is never drawn, the menus'
    ///   lists and settings are not drawn in game, and panels that are switched off draw nothing;
    /// - only the changed rectangles, when only fast-changing HUD values changed: the heading,
    ///   the radar, the FPS and BGM pills, the crosshair and hitmarker, the vitals card, the
    ///   weapon dock, the camcorder timecode, or a game element (the number of elements
    ///   unchanged). With a menu open only the radar and the pills count as fast, since the menus
    ///   show the rest. Each rectangle is cleared and the whole drawing sequence (HUD, game
    ///   elements, dialogue, panels, menu) is drawn again clipped to it;
    /// - everything, for any other change: messages, prompts, dialogue, titles, quests, panel
    ///   switches, the open screen and its selection, the size.
    ///
    /// [`UiController::overlay_revision`] and [`UiController::overlay_dirty_rects`] describe the
    /// last change, so a renderer can upload only that (`FrameScene::hud_overlay_revision`).
    pub fn render_rgba_cached(&mut self, ctx: &UiRenderContext, w: u32, h: u32) -> &[u8] {
        let change = match &self.overlay_cache {
            Some(cache) if cache.w == w && cache.h == h && self.ui_state_is(&cache.ui) => {
                overlay_change(&cache.ctx, ctx, self.screen == UiScreen::InGame)
            }
            _ => OverlayChange::Full,
        };
        match change {
            OverlayChange::None => {}
            // Below this size `render_rgba` draws nothing.
            OverlayChange::Partial(dirty) if w >= 160 && h >= 120 => self.redraw_partial(ctx, &dirty),
            _ => self.redraw_full(ctx, w, h),
        }
        &self.overlay_cache.as_ref().expect("overlay cache was just filled").rgba
    }

    fn redraw_full(&mut self, ctx: &UiRenderContext, w: u32, h: u32) {
        let revision = self.overlay_revision() + 1;
        let mut buf = self.overlay_cache.take().map(|c| c.rgba).unwrap_or_default();
        buf.clear();
        let mut c = UiCanvas::from_rgba(w, h, buf);
        if w >= 160 && h >= 120 {
            self.draw_all(&mut c, ctx, ui_scale(h));
        }
        self.overlay_redraws += 1;
        self.overlay_cache =
            Some(OverlayCache { ctx: ctx.clone(), ui: self.ui_state(), w, h, rgba: c.rgba, revision, dirty: None });
    }

    /// Clear and redraw the rectangles of the regions in `dirty`, each as old rectangle (from the
    /// cached context) united with new rectangle. Regions that draw nothing in either context
    /// (hidden panels) cost nothing: no redraw, no new revision.
    fn redraw_partial(&mut self, ctx: &UiRenderContext, dirty: &DirtyRegions) {
        let Some(mut cache) = self.overlay_cache.take() else {
            return;
        };
        let (w, h, s) = (cache.w as i32, cache.h as i32, ui_scale(cache.h));
        let mut rects: Vec<Rect> = Vec::new();
        for region in HudRegion::ALL {
            if dirty.regions[region as usize]
                && let Some(r) = Rect::union_of(region.rect(&cache.ctx, w, h, s), region.rect(ctx, w, h, s))
            {
                rects.push(r);
            }
        }
        for &i in &dirty.custom {
            let old = custom_element_rect(&cache.ctx.custom[i], w, h, s);
            if let Some(r) = Rect::union_of(old, custom_element_rect(&ctx.custom[i], w, h, s)) {
                rects.push(r);
            }
        }
        if rects.is_empty() {
            cache.ctx = ctx.clone();
            self.overlay_cache = Some(cache);
            return;
        }
        let mut c = UiCanvas::from_rgba(cache.w, cache.h, std::mem::take(&mut cache.rgba));
        for r in &rects {
            for y in r.y..r.y + r.h {
                let start = ((y * w + r.x) * 4) as usize;
                c.rgba[start..start + (r.w * 4) as usize].fill(0);
            }
            c.set_clip(Some([r.x, r.y, r.w, r.h]));
            self.draw_all(&mut c, ctx, s);
        }
        cache.rgba = c.rgba;
        cache.ctx = ctx.clone();
        cache.revision += 1;
        cache.dirty = Some(rects.iter().map(|r| [r.x as u32, r.y as u32, r.w as u32, r.h as u32]).collect());
        self.overlay_partial_redraws += 1;
        self.overlay_cache = Some(cache);
    }

    fn ui_state(&self) -> OverlayUiState {
        OverlayUiState {
            screen: self.screen,
            selected: self.selected,
            codex_tab: self.codex_tab,
            codex_scroll: self.codex_scroll,
            dialogue_selected: self.dialogue_selected,
            level_scroll: self.level_scroll,
            control_rows: self.control_rows.clone(),
        }
    }

    fn ui_state_is(&self, st: &OverlayUiState) -> bool {
        st.screen == self.screen
            && st.selected == self.selected
            && st.codex_tab == self.codex_tab
            && st.codex_scroll == self.codex_scroll
            && st.dialogue_selected == self.dialogue_selected
            && st.level_scroll == self.level_scroll
            && st.control_rows == self.control_rows
    }

    /// How many times [`UiController::render_rgba_cached`] redrew the whole overlay (partial
    /// redraws are counted by [`UiController::overlay_partial_redraw_count`]).
    pub fn overlay_redraw_count(&self) -> u64 {
        self.overlay_redraws
    }

    /// How many times [`UiController::render_rgba_cached`] redrew only changed rectangles.
    pub fn overlay_partial_redraw_count(&self) -> u64 {
        self.overlay_partial_redraws
    }

    /// Number of times the cached overlay changed (full or partial redraw); `0` before the
    /// first [`UiController::render_rgba_cached`]. A renderer that remembers the revision it
    /// uploaded last can skip an unchanged overlay (`FrameScene::hud_overlay_revision`).
    pub fn overlay_revision(&self) -> u64 {
        self.overlay_cache.as_ref().map_or(0, |c| c.revision)
    }

    /// Rectangles `[x, y, w, h]` (inside the overlay) changed by the last change, from revision
    /// `overlay_revision() - 1` to `overlay_revision()`: `None` = the whole overlay.
    pub fn overlay_dirty_rects(&self) -> Option<&[[u32; 4]]> {
        self.overlay_cache.as_ref().and_then(|c| c.dirty.as_deref())
    }

    /// The overlay from the last [`UiController::render_rgba_cached`] call.
    pub fn cached_overlay(&self) -> Option<&[u8]> {
        self.overlay_cache.as_ref().map(|c| c.rgba.as_slice())
    }
}

/// What [`UiController::render_rgba_cached`] must redraw for a new context.
enum OverlayChange {
    /// Nothing that is drawn changed.
    None,
    /// Only these regions' fast fields changed.
    Partial(DirtyRegions),
    Full,
}

/// Regions whose fast fields changed: `regions[HudRegion as usize]`, and the indices of the
/// changed game elements.
struct DirtyRegions {
    regions: [bool; HudRegion::ALL.len()],
    custom: Vec<usize>,
}

/// HUD parts whose values change from frame to frame and that are redrawn on their own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HudRegion {
    Camcorder,
    Compass,
    RightColumn,
    Crosshair,
    Vitals,
    WeaponDock,
}

impl HudRegion {
    const ALL: [HudRegion; 6] = [
        HudRegion::Camcorder,
        HudRegion::Compass,
        HudRegion::RightColumn,
        HudRegion::Crosshair,
        HudRegion::Vitals,
        HudRegion::WeaponDock,
    ];

    /// The region's rectangle on a `w x h` overlay, `None` when it draws nothing.
    fn rect(self, ctx: &UiRenderContext, w: i32, h: i32, s: i32) -> Option<Rect> {
        match self {
            HudRegion::Camcorder => camcorder_rect(ctx, w, h, s),
            HudRegion::Compass => compass_rect(ctx, w, h, s),
            HudRegion::RightColumn => right_column_rect(ctx, w, h, s),
            HudRegion::Crosshair => crosshair_rect(ctx, w, h, s),
            HudRegion::Vitals => vitals_rect(ctx, w, h, s),
            HudRegion::WeaponDock => weapon_dock_rect(ctx, w, h, s),
        }
    }
}

/// Floats are compared bit for bit: a NaN from a game still hits the cache, and `-0.0` (which
/// can print as `-0`) is a change.
fn same_f32(a: f32, b: f32) -> bool {
    a.to_bits() == b.to_bits()
}

fn same_opt_f32(a: Option<f32>, b: Option<f32>) -> bool {
    match (a, b) {
        (Some(a), Some(b)) => same_f32(a, b),
        (a, b) => a.is_none() && b.is_none(),
    }
}

fn same_minimap(a: &Option<UiMinimapSnapshot>, b: &Option<UiMinimapSnapshot>) -> bool {
    let (Some(a), Some(b)) = (a, b) else {
        return a.is_none() && b.is_none();
    };
    let UiMinimapSnapshot { cells, dots, player_yaw, mirrored } = a;
    same_f32(*player_yaw, b.player_yaw)
        && *mirrored == b.mirrored
        && cells.len() == b.cells.len()
        && dots.len() == b.dots.len()
        && cells.iter().zip(&b.cells).all(|(p, q)| {
            let UiMinimapCell { dx, dy, is_exit, is_open_sky } = p;
            same_f32(*dx, q.dx) && same_f32(*dy, q.dy) && *is_exit == q.is_exit && *is_open_sky == q.is_open_sky
        })
        && dots.iter().zip(&b.dots).all(|(p, q)| {
            let UiMinimapDot { dx, dy, color, is_quest } = p;
            same_f32(*dx, q.dx) && same_f32(*dy, q.dy) && *color == q.color && *is_quest == q.is_quest
        })
}

fn same_npcs(a: &[UiNpcSummary], b: &[UiNpcSummary]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(p, q)| {
            let UiNpcSummary {
                id,
                name,
                title,
                faction,
                role_label,
                disposition_label,
                disposition_color,
                portrait_color,
                behavior_label,
                distance_cells,
                talked,
                has_quest,
            } = p;
            *id == q.id
                && *name == q.name
                && *title == q.title
                && *faction == q.faction
                && *role_label == q.role_label
                && *disposition_label == q.disposition_label
                && *disposition_color == q.disposition_color
                && *portrait_color == q.portrait_color
                && *behavior_label == q.behavior_label
                && same_opt_f32(*distance_cells, q.distance_cells)
                && *talked == q.talked
                && *has_quest == q.has_quest
        })
}

fn same_settings(a: &UiSettingsSnapshot, b: &UiSettingsSnapshot) -> bool {
    let UiSettingsSnapshot {
        bus_volumes,
        ray_quality_label,
        upscaler_label,
        preset_label,
        debug_view_label,
        post_profile_label,
        show_minimap,
        show_telemetry,
    } = a;
    bus_volumes.iter().zip(&b.bus_volumes).all(|(x, y)| same_f32(*x, *y))
        && *ray_quality_label == b.ray_quality_label
        && *upscaler_label == b.upscaler_label
        && *preset_label == b.preset_label
        && *debug_view_label == b.debug_view_label
        && *post_profile_label == b.post_profile_label
        && *show_minimap == b.show_minimap
        && *show_telemetry == b.show_telemetry
}

fn same_custom(a: &UiCustomElement, b: &UiCustomElement) -> bool {
    use UiCustomElement as E;
    let same2 = |p: &[f32; 2], q: &[f32; 2]| same_f32(p[0], q[0]) && same_f32(p[1], q[1]);
    match (a, b) {
        (
            E::Label { anchor, offset, text, color, scale },
            E::Label { anchor: anchor2, offset: offset2, text: text2, color: color2, scale: scale2 },
        ) => {
            anchor == anchor2 && same2(offset, offset2) && text == text2 && color == color2 && same_f32(*scale, *scale2)
        }
        (
            E::Bar { anchor, offset, width, label, fraction, color },
            E::Bar {
                anchor: anchor2,
                offset: offset2,
                width: width2,
                label: label2,
                fraction: fraction2,
                color: color2,
            },
        ) => {
            anchor == anchor2
                && same2(offset, offset2)
                && same_f32(*width, *width2)
                && label == label2
                && same_f32(*fraction, *fraction2)
                && color == color2
        }
        (
            E::Counter { anchor, offset, label, value, color },
            E::Counter { anchor: anchor2, offset: offset2, label: label2, value: value2, color: color2 },
        ) => anchor == anchor2 && same2(offset, offset2) && label == label2 && value == value2 && color == color2,
        (E::Banner { text, subtitle, color }, E::Banner { text: text2, subtitle: subtitle2, color: color2 }) => {
            text == text2 && subtitle == subtitle2 && color == color2
        }
        _ => false,
    }
}

/// Classify the change from `old` to `new` (same size and UI state) for
/// [`UiController::render_rgba_cached`]. `in_game`: no menu is open.
fn overlay_change(old: &UiRenderContext, new: &UiRenderContext, in_game: bool) -> OverlayChange {
    // Every field is named, so that a new one cannot be left out of this classification.
    let UiRenderContext {
        profile,
        game_status,
        title,
        objective,
        status_line: _, // never drawn
        message,
        dialogue,
        dialogue_tree,
        nearby_prompt,
        npcs,
        quests,
        minimap,
        health,
        max_health,
        stamina,
        battery,
        ammo,
        max_ammo,
        weapon_label,
        reserve_ammo,
        reserve_infinite,
        reload_progress,
        grounded,
        crouched,
        mirrored,
        flashlight_on,
        player_yaw,
        hitmarker_alpha,
        hurt_alpha,
        hurt_angle,
        fps,
        items,
        active_music,
        elapsed_secs,
        crosshair,
        panels,
        game_over_text,
        victory_text,
        has_level_manager,
        levels,
        settings,
        asset_stats,
        custom,
    } = new;
    let slow = *profile != old.profile
        || *game_status != old.game_status
        || *title != old.title
        || *objective != old.objective
        || *message != old.message
        || *dialogue != old.dialogue
        || *dialogue_tree != old.dialogue_tree
        || *nearby_prompt != old.nearby_prompt
        || *quests != old.quests
        || *mirrored != old.mirrored
        || *crosshair != old.crosshair
        || *panels != old.panels
        || *game_over_text != old.game_over_text
        || *victory_text != old.victory_text
        || *has_level_manager != old.has_level_manager
        || settings.show_minimap != old.settings.show_minimap
        || settings.show_telemetry != old.settings.show_telemetry
        || custom.len() != old.custom.len();
    if slow {
        return OverlayChange::Full;
    }

    let mut regions = [false; HudRegion::ALL.len()];
    let mut mark = |region: HudRegion, changed: bool| regions[region as usize] |= changed;
    let in_dialogue = hud_in_dialogue(new);
    mark(HudRegion::Compass, panels.compass && !same_f32(*player_yaw, old.player_yaw));
    mark(
        HudRegion::RightColumn,
        (panels.minimap && settings.show_minimap && !same_minimap(minimap, &old.minimap))
            || (panels.telemetry
                && settings.show_telemetry
                && (!same_f32(*fps, old.fps) || *active_music != old.active_music)),
    );
    mark(
        HudRegion::Vitals,
        (!in_game || (panels.vitals && !in_dialogue))
            && (!same_f32(*health, old.health)
                || !same_f32(*max_health, old.max_health)
                || !same_f32(*stamina, old.stamina)
                || !same_f32(*battery, old.battery)
                || *flashlight_on != old.flashlight_on
                || *crouched != old.crouched
                || *grounded != old.grounded),
    );
    mark(
        HudRegion::Crosshair,
        dialogue_tree.is_none()
            && ((*crosshair && (*grounded != old.grounded || !same_f32(*hitmarker_alpha, old.hitmarker_alpha)))
                || !same_f32(*hurt_alpha, old.hurt_alpha)
                || !same_opt_f32(*hurt_angle, old.hurt_angle)),
    );
    mark(
        HudRegion::WeaponDock,
        (!in_game || (panels.weapon_dock && !in_dialogue))
            && (*ammo != old.ammo
                || *max_ammo != old.max_ammo
                || *weapon_label != old.weapon_label
                || *reserve_ammo != old.reserve_ammo
                || *reserve_infinite != old.reserve_infinite
                || !same_opt_f32(*reload_progress, old.reload_progress)
                || *items != old.items
                || npcs.len() != old.npcs.len()),
    );
    // Drawn only in the camcorder badge (no region without `RetroCamcorder`) and the pause panel.
    mark(
        HudRegion::Camcorder,
        (!in_game || (*profile == PostProfile::RetroCamcorder && panels.title_card))
            && !same_f32(*elapsed_secs, old.elapsed_secs),
    );
    let changed_custom: Vec<usize> = (0..custom.len()).filter(|&i| !same_custom(&custom[i], &old.custom[i])).collect();

    if !in_game {
        // The menus show the health, the elapsed time, the items, the quests and NPCs, the
        // levels, the settings and the asset statistics; under a menu only the radar and the
        // pills, which no menu shows, are redrawn on their own.
        let menu_only = *levels != old.levels
            || *asset_stats != old.asset_stats
            || !same_npcs(npcs, &old.npcs)
            || !same_settings(settings, &old.settings);
        let hud_only = HudRegion::ALL.iter().any(|&r| r != HudRegion::RightColumn && regions[r as usize]);
        if menu_only || hud_only || !changed_custom.is_empty() {
            return OverlayChange::Full;
        }
    }
    if changed_custom.is_empty() && !regions.contains(&true) {
        return OverlayChange::None;
    }
    OverlayChange::Partial(DirtyRegions { regions, custom: changed_custom })
}

#[inline]
fn ui_scale(h: u32) -> i32 {
    if h >= 1000 {
        3
    } else if h >= 580 {
        2
    } else {
        1
    }
}

// ============================================================================
// 1. IN-GAME GLASSMORPHIC HUD (COMPASS, MINIMAP, RETICLE, VITALS, QUEST DOCK)
// ============================================================================

/// The weapon dock's two texts: `"<label> <ammo>/<magazine>"` and, on the right, `RELOAD` while
/// reloading or the reserve (`+120`, `+INF`) for weapons that have one.
fn weapon_dock_text(ctx: &UiRenderContext) -> (String, Option<String>) {
    let main = format!("{} {:02}/{:02}", ctx.weapon_label, ctx.ammo, ctx.max_ammo);
    let side = if ctx.reload_progress.is_some() {
        Some("RELOAD".to_string())
    } else if ctx.reserve_infinite {
        Some("+INF".to_string())
    } else {
        ctx.reserve_ammo.map(|r| format!("+{r}"))
    };
    (main, side)
}

/// The built-in HUD, one panel after the other. Each panel function checks on its own whether
/// it is drawn, so that its `*_rect` (the bounds it paints, for partial redraws) agrees with it.
fn draw_ingame_hud(c: &mut UiCanvas, ctx: &UiRenderContext, s: i32) {
    draw_title_card(c, ctx, s);
    draw_compass(c, ctx, s);
    draw_right_column(c, ctx, s);
    draw_crosshair(c, ctx, s);
    draw_vitals(c, ctx, s);
    draw_weapon_dock(c, ctx, s);
    if ctx.panels.messages && !hud_in_dialogue(ctx) {
        let w = c.width as i32;
        draw_toast(c, ctx, w, 10 * s, s);
    }
}

/// Bottom combat docks and the centre toast are hidden while a dialogue is open, so the
/// dialogue card frames the NPC cleanly with zero overlap.
fn hud_in_dialogue(ctx: &UiRenderContext) -> bool {
    ctx.dialogue_tree.is_some() || ctx.dialogue.is_some()
}

/// Bounds of everything `draw` paints on a `w x h` overlay (clamped to it), `None` when it
/// paints nothing. Measured by running the drawing code on a recording canvas, so the bounds
/// cannot drift from what is drawn.
fn painted_rect(w: i32, h: i32, draw: impl FnOnce(&mut UiCanvas)) -> Option<Rect> {
    let mut c = UiCanvas::recorder(w.max(0) as u32, h.max(0) as u32);
    draw(&mut c);
    c.recorded().map(|[x0, y0, x1, y1]| Rect { x: x0, y: y0, w: x1 - x0, h: y1 - y0 })
}

/// The camcorder badge with its timecode (`RetroCamcorder` only; the title card is not a fast
/// region).
fn camcorder_rect(ctx: &UiRenderContext, w: i32, h: i32, s: i32) -> Option<Rect> {
    if ctx.profile != PostProfile::RetroCamcorder {
        return None;
    }
    painted_rect(w, h, |c| draw_title_card(c, ctx, s))
}

fn compass_rect(ctx: &UiRenderContext, w: i32, h: i32, s: i32) -> Option<Rect> {
    painted_rect(w, h, |c| draw_compass(c, ctx, s))
}

/// Radar and the BGM / FPS pills under it.
fn right_column_rect(ctx: &UiRenderContext, w: i32, h: i32, s: i32) -> Option<Rect> {
    painted_rect(w, h, |c| draw_right_column(c, ctx, s))
}

/// Reticle, hitmarker arms and the hurt indicator.
fn crosshair_rect(ctx: &UiRenderContext, w: i32, h: i32, s: i32) -> Option<Rect> {
    painted_rect(w, h, |c| draw_crosshair(c, ctx, s))
}

fn vitals_rect(ctx: &UiRenderContext, w: i32, h: i32, s: i32) -> Option<Rect> {
    painted_rect(w, h, |c| draw_vitals(c, ctx, s))
}

fn weapon_dock_rect(ctx: &UiRenderContext, w: i32, h: i32, s: i32) -> Option<Rect> {
    painted_rect(w, h, |c| draw_weapon_dock(c, ctx, s))
}

/// Title / objective card, or the camcorder badge in its place.
fn draw_title_card(c: &mut UiCanvas, ctx: &UiRenderContext, s: i32) {
    let w = c.width as i32;
    let pad = 10 * s;
    let sub_s = (s - 1).max(1);

    // Retro VHS camcorder badge if in RetroCamcorder profile (in the title card's place)
    if ctx.panels.title_card && ctx.profile == PostProfile::RetroCamcorder {
        let rec_w = 68 * s;
        let rec_h = 18 * s;
        c.draw_glass_panel(pad, pad, rec_w, rec_h, 5.0 * s as f32, [235, 58, 52], 180);
        c.fill_circle_aa((pad + 10 * s) as f32, (pad + rec_h / 2) as f32, 3.5 * s as f32, [248, 52, 46, 250]);
        c.draw_text_crisp(pad + 18 * s, pad + 5 * s, "REC", s, [252, 248, 240, 245], true);
        let mins = (ctx.elapsed_secs as u32) / 60;
        let secs = (ctx.elapsed_secs as u32) % 60;
        let frames = (ctx.elapsed_secs.fract() * 30.0) as u32;
        let tc = format!("TC 00:{mins:02}:{secs:02}:{frames:02}");
        c.draw_text_crisp(pad + rec_w + 8 * s, pad + 5 * s, &tc, s, [242, 238, 224, 225], true);
    } else if ctx.panels.title_card {
        // Top-Left World & Active Objective Glass Card
        let card_w = (w * 36 / 100).clamp(185 * s, 260 * s);
        let card_h = 30 * s;
        c.draw_glass_panel(pad, pad, card_w, card_h, 6.0 * s as f32, [68, 198, 255], 178);
        // Accent vertical indicator bar on left edge
        c.fill_rounded_rect(pad + 4 * s, pad + 5 * s, 2 * s, card_h - 10 * s, s as f32, [74, 212, 255, 235]);

        let title_t = truncate_text_px(&ctx.title, card_w - 18 * s, s);
        c.draw_text_crisp(pad + 10 * s, pad + 5 * s, &title_t, s, [244, 250, 255, 250], true);

        let obj_text = ctx
            .quests
            .iter()
            .find(|q| !q.completed)
            .map(|q| format!("Quest: {}", q.objective))
            .unwrap_or_else(|| ctx.objective.clone());
        if !obj_text.is_empty() {
            let obj_t = truncate_text_px(&obj_text, card_w - 18 * s, sub_s);
            c.draw_text_crisp(pad + 10 * s, pad + 17 * s, &obj_t, sub_s, [132, 224, 255, 235], true);
        }
    }
}

fn draw_compass(c: &mut UiCanvas, ctx: &UiRenderContext, s: i32) {
    let w = c.width as i32;
    let pad = 10 * s;

    // Top-Center Smooth Cardinal Compass Strip (only when screen is wide enough)
    if w >= 560 && ctx.panels.compass {
        draw_compass_strip(c, w / 2, pad, (130 * s).min(w / 4), 16 * s, ctx.player_yaw, ctx.mirrored, s);
    }
}

fn draw_right_column(c: &mut UiCanvas, ctx: &UiRenderContext, s: i32) {
    let w = c.width as i32;
    let h = c.height as i32;
    let pad = 10 * s;
    let sub_s = (s - 1).max(1);

    // Top-Right Portal-Aware Minimap Radar & BGM / Telemetry Chips
    let mut right_cursor_y = pad;
    if ctx.panels.minimap
        && ctx.settings.show_minimap
        && let Some(mm) = &ctx.minimap
    {
        let map_sz = (70 * s).min(h / 4);
        let mx = w - pad - map_sz;
        draw_minimap_radar(c, mx, right_cursor_y, map_sz, mm, sub_s);
        right_cursor_y += map_sz + 5 * s;
    }

    // Compact Audio Center BGM & Telemetry pill under minimap
    if ctx.panels.telemetry && ctx.settings.show_telemetry {
        if let Some(tr) = &ctx.active_music {
            let clean = tr.replace("track_", "").replace('_', " ");
            let badge = format!("BGM {}", truncate_text_px(&clean, 100 * s, sub_s));
            let bw = UiCanvas::measure_text(&badge, sub_s) + 12 * sub_s;
            let bx = (w - pad - bw).max(pad);
            c.draw_pill(
                bx,
                right_cursor_y,
                &badge,
                sub_s,
                [12, 20, 32, 185],
                [84, 178, 235, 165],
                [172, 224, 252, 235],
            );
            right_cursor_y += UiCanvas::line_height(sub_s) + 9 * sub_s;
        }
        let fps_txt = format!("{:.0} FPS · [TAB] CODEX", ctx.fps.clamp(1.0, 999.0));
        let fw = UiCanvas::measure_text(&fps_txt, sub_s) + 12 * sub_s;
        let fx = (w - pad - fw).max(pad);
        c.draw_pill(fx, right_cursor_y, &fps_txt, sub_s, [10, 16, 26, 170], [68, 96, 128, 140], [185, 208, 228, 220]);
    }
}

fn draw_crosshair(c: &mut UiCanvas, ctx: &UiRenderContext, s: i32) {
    let w = c.width as i32;
    let h = c.height as i32;

    // Center Dynamic Reticle + Hitmarker
    if ctx.crosshair && ctx.dialogue_tree.is_none() {
        let cx = w as f32 * 0.5;
        let cy = h as f32 * 0.5;
        let gap = (if ctx.grounded { 4.5 } else { 8.0 }) * s as f32;
        let arm = 4.5 * s as f32;
        let ret_col = if ctx.nearby_prompt.is_some() { [110, 245, 212, 235] } else { [232, 246, 255, 210] };
        let t = (1.2 * s as f32).max(1.2);
        c.draw_line_aa(cx - gap - arm, cy, cx - gap, cy, t, ret_col);
        c.draw_line_aa(cx + gap, cy, cx + gap + arm, cy, t, ret_col);
        c.draw_line_aa(cx, cy - gap - arm, cx, cy - gap, t, ret_col);
        c.draw_line_aa(cx, cy + gap, cx, cy + gap + arm, t, ret_col);
        c.fill_circle_aa(cx, cy, (1.1 * s as f32).max(1.2), ret_col);

        if ctx.hitmarker_alpha > 0.02 {
            let ha = (ctx.hitmarker_alpha.clamp(0.0, 1.0) * 245.0) as u8;
            let hc = [255, 118, 72, ha];
            let d0 = 4.0 * s as f32;
            let d1 = 9.5 * s as f32;
            c.draw_line_aa(cx - d1, cy - d1, cx - d0, cy - d0, t * 1.15, hc);
            c.draw_line_aa(cx + d0, cy - d0, cx + d1, cy - d1, t * 1.15, hc);
            c.draw_line_aa(cx - d1, cy + d1, cx - d0, cy + d0, t * 1.15, hc);
            c.draw_line_aa(cx + d0, cy + d0, cx + d1, cy + d1, t * 1.15, hc);
        }
    }
    draw_hurt_indicator(c, ctx, s);
}

/// The hurt indicator: a red arc round the screen centre on the side the damage came from
/// ([`UiRenderContext::hurt_angle`]), or a full thin ring when the source is unknown, fading
/// with [`UiRenderContext::hurt_alpha`]. Part of the crosshair region for partial redraws.
fn draw_hurt_indicator(c: &mut UiCanvas, ctx: &UiRenderContext, s: i32) {
    if ctx.dialogue_tree.is_some() || !ctx.hurt_alpha.is_finite() || ctx.hurt_alpha <= 0.02 {
        return;
    }
    let cx = c.width as f32 * 0.5;
    let cy = c.height as f32 * 0.5;
    let alpha = (ctx.hurt_alpha.clamp(0.0, 1.0) * 235.0) as u8;
    let col = [246, 52, 52, alpha];
    let radius = 30.0 * s as f32;
    // Clockwise from straight up, in screen space (y grows downward).
    let at = |a: f32| (cx + radius * a.sin(), cy - radius * a.cos());
    let (from, to, thickness) = match ctx.hurt_angle.filter(|a| a.is_finite()) {
        Some(a) => (a - HURT_ARC_HALF_WIDTH, a + HURT_ARC_HALF_WIDTH, 3.2 * s as f32),
        None => (0.0, std::f32::consts::TAU, (1.4 * s as f32).max(1.4)),
    };
    let steps = (((to - from) / 0.12).ceil() as usize).max(1);
    let mut p0 = at(from);
    for i in 1..=steps {
        let p1 = at(from + (to - from) * i as f32 / steps as f32);
        c.draw_line_aa(p0.0, p0.1, p1.0, p1.1, thickness, col);
        p0 = p1;
    }
}

/// Half the angle (radians) the hurt indicator's arc spans round the direction of the damage.
const HURT_ARC_HALF_WIDTH: f32 = 0.55;

fn draw_vitals(c: &mut UiCanvas, ctx: &UiRenderContext, s: i32) {
    let h = c.height as i32;
    let pad = 10 * s;
    let sub_s = (s - 1).max(1);

    if ctx.panels.vitals && !hud_in_dialogue(ctx) {
        // Bottom-Left Vitals & Telemetry Glass Card
        let vit_w = 136 * s;
        let vit_h = 44 * s;
        let vit_y = h - pad - vit_h;
        let hp_frac = (ctx.health / ctx.max_health.max(1.0)).clamp(0.0, 1.0);
        let hp_accent = if hp_frac > 0.35 { [52, 218, 152] } else { [244, 72, 72] };
        c.draw_glass_panel(pad, vit_y, vit_w, vit_h, 6.0 * s as f32, hp_accent, 188);

        // HP Bar
        let bx = pad + 8 * s;
        let bw = vit_w - 16 * s;
        let bh = 10 * s;
        draw_glass_bar(
            c,
            bx,
            vit_y + 6 * s,
            bw,
            bh,
            hp_frac,
            [hp_accent[0], hp_accent[1], hp_accent[2], 235],
            [
                hp_accent[0].saturating_add(36),
                hp_accent[1].saturating_add(24),
                hp_accent[2].saturating_add(24),
                245,
            ],
            &format!("HP {:3.0}/{:.0}", ctx.health.max(0.0), ctx.max_health),
            sub_s,
        );

        // Stamina Bar
        draw_glass_bar(
            c,
            bx,
            vit_y + 19 * s,
            bw,
            8 * s,
            ctx.stamina.clamp(0.0, 1.0),
            [44, 156, 238, 225],
            [98, 214, 255, 240],
            &format!("STAMINA {:3.0}%", ctx.stamina * 100.0),
            sub_s,
        );

        // Status pills along bottom of vitals card
        let mut px_cur = bx;
        let py_pills = vit_y + 30 * s;
        let light_lbl =
            if ctx.flashlight_on { format!("LIGHT {:02.0}%", ctx.battery * 100.0) } else { "LIGHT OFF".into() };
        let lw = c.draw_pill(
            px_cur,
            py_pills,
            &light_lbl,
            sub_s,
            if ctx.flashlight_on { [24, 52, 70, 210] } else { [18, 24, 34, 190] },
            if ctx.flashlight_on { [110, 224, 255, 200] } else { [76, 92, 114, 140] },
            if ctx.flashlight_on { [224, 248, 255, 245] } else { [162, 178, 198, 215] },
        );
        px_cur += lw + 4 * s;
        if ctx.mirrored {
            c.draw_pill(
                px_cur,
                py_pills,
                "MIRRORED",
                sub_s,
                [64, 24, 72, 220],
                [236, 108, 255, 220],
                [252, 210, 255, 250],
            );
        } else if ctx.crouched {
            c.draw_pill(
                px_cur,
                py_pills,
                "CROUCH",
                sub_s,
                [30, 42, 60, 200],
                [128, 172, 220, 180],
                [220, 236, 250, 235],
            );
        } else {
            c.draw_pill(
                px_cur,
                py_pills,
                if ctx.grounded { "GROUNDED" } else { "AIRBORNE" },
                sub_s,
                [18, 28, 42, 195],
                [74, 114, 152, 155],
                [180, 210, 235, 225],
            );
        }
    }
}

fn draw_weapon_dock(c: &mut UiCanvas, ctx: &UiRenderContext, s: i32) {
    let w = c.width as i32;
    let h = c.height as i32;
    let pad = 10 * s;
    let sub_s = (s - 1).max(1);

    if ctx.panels.weapon_dock && !hud_in_dialogue(ctx) {
        // Bottom-Right Plasma Charge, Quest Counter & Inventory Dock
        let dock_w = 142 * s;
        let has_items = !ctx.items.is_empty();
        let dock_h = if has_items { 48 * s } else { 36 * s };
        let dock_x = w - pad - dock_w;
        let dock_y = h - pad - dock_h;
        c.draw_glass_panel(dock_x, dock_y, dock_w, dock_h, 6.0 * s as f32, [74, 196, 255], 188);

        // Equipped weapon: name and magazine on the left, reserve (or RELOAD) on the right
        let (ammo_lbl, side_lbl) = weapon_dock_text(ctx);
        let side_w = side_lbl.as_deref().map_or(0, |t| UiCanvas::measure_text(t, s) + 6 * s);
        if let Some(t) = &side_lbl {
            let col = if ctx.reload_progress.is_some() { [255, 196, 92, 250] } else { [128, 190, 220, 235] };
            let tx = dock_x + dock_w - 8 * s - UiCanvas::measure_text(t, s);
            c.draw_text_crisp(tx, dock_y + 6 * s, t, s, col, true);
        }
        let ammo_lbl = truncate_text_px(&ammo_lbl, dock_w - 16 * s - side_w, s);
        c.draw_text_crisp(dock_x + 8 * s, dock_y + 6 * s, &ammo_lbl, s, [172, 238, 255, 250], true);

        // Segmented magazine bar (amber reload progress while reloading)
        let seg_x = dock_x + 8 * s;
        let seg_y = dock_y + 18 * s;
        let seg_w = dock_w - 16 * s;
        let segs = 12i32;
        let seg_gap = 2 * s;
        let one_w = ((seg_w - seg_gap * (segs - 1)) / segs).max(2);
        let (fill, on_col) = match ctx.reload_progress {
            Some(p) => (p.clamp(0.0, 1.0), [255, 184, 72, 235]),
            None => (ctx.ammo as f32 / ctx.max_ammo.max(1) as f32, [68, 214, 255, 235]),
        };
        let filled_segs = (fill * segs as f32).ceil() as i32;
        for i in 0..segs {
            let sx = seg_x + i * (one_w + seg_gap);
            let col = if i < filled_segs { on_col } else { [24, 38, 56, 175] };
            c.fill_rounded_rect(sx, seg_y, one_w, 5 * s, 1.5 * s as f32, col);
        }

        // Active quest / NPC count summary line
        let active_q = ctx.quests.iter().filter(|q| !q.completed).count();
        let done_q = ctx.quests.iter().filter(|q| q.completed).count();
        let meta_txt = format!("NPCS {} · QUESTS {}/{}", ctx.npcs.len(), done_q, active_q + done_q);
        c.draw_text_crisp(dock_x + 8 * s, dock_y + 26 * s, &meta_txt, sub_s, [184, 210, 234, 225], true);

        if has_items {
            let inv_str = truncate_text_px(&format!("ITEMS: {}", ctx.items.join(", ")), dock_w - 16 * s, sub_s);
            c.draw_text_crisp(dock_x + 8 * s, dock_y + 36 * s, &inv_str, sub_s, [252, 218, 108, 245], true);
        }
    }
}

/// Center-top toast notification banner (`HudState::message`).
fn draw_toast(c: &mut UiCanvas, ctx: &UiRenderContext, w: i32, pad: i32, s: i32) {
    if let Some(msg) = &ctx.message {
        let tw = UiCanvas::measure_text(msg, s).min(w - 40 * s);
        let pw = tw + 20 * s;
        let ph = 18 * s;
        let mx = (w - pw) / 2;
        let my = pad + 26 * s;
        c.draw_glass_panel(mx, my, pw, ph, 6.0 * s as f32, [248, 206, 86], 208);
        let t_msg = truncate_text_px(msg, pw - 16 * s, s);
        c.draw_text_centered(w / 2, my + 5 * s, &t_msg, s, [255, 248, 214, 255], true);
    }
}

#[allow(clippy::too_many_arguments, reason = "positional HUD drawing helper over the UiCanvas calls it wraps")]
fn draw_compass_strip(c: &mut UiCanvas, cx: i32, y: i32, w: i32, h: i32, yaw: f32, mirrored: bool, s: i32) {
    let x = cx - w / 2;
    let accent = if mirrored { [220, 110, 255] } else { [82, 202, 255] };
    c.draw_glass_panel(x, y, w, h, 5.0 * s as f32, accent, 170);

    let sub_s = (s - 1).max(1);
    let deg = yaw.to_degrees().rem_euclid(360.0);
    let markers: [(f32, &str); 8] = [
        (0.0, "E"),
        (45.0, "NE"),
        (90.0, "N"),
        (135.0, "NW"),
        (180.0, "W"),
        (225.0, "SW"),
        (270.0, "S"),
        (315.0, "SE"),
    ];
    let px_per_deg = (w as f32) / 135.0;
    for (m_deg, lbl) in markers {
        let mut diff = m_deg - deg;
        while diff > 180.0 {
            diff -= 360.0;
        }
        while diff < -180.0 {
            diff += 360.0;
        }
        if diff.abs() > 62.0 {
            continue;
        }
        let mx = cx + (diff * px_per_deg) as i32;
        let is_cardinal = lbl.len() == 1;
        let col = if lbl == "N" {
            [255, 198, 86, 250]
        } else if is_cardinal {
            [236, 246, 255, 235]
        } else {
            [148, 178, 206, 180]
        };
        c.draw_text_centered(mx, y + 4 * s, lbl, sub_s, col, true);
    }

    // Center heading caret tick
    c.fill_rect(cx - 1, y + h - 4 * s, 2, 3 * s, [accent[0], accent[1], accent[2], 240]);
}

fn draw_minimap_radar(c: &mut UiCanvas, x: i32, y: i32, size: i32, mm: &UiMinimapSnapshot, sub_s: i32) {
    let accent = if mm.mirrored { [224, 114, 255] } else { [74, 212, 255] };
    c.draw_glass_panel(x, y, size, size, 8.0, accent, 196);

    let cx = x as f32 + size as f32 * 0.5;
    let cy = y as f32 + size as f32 * 0.48;
    let cell_px = (size as f32) / 9.2;
    let pad_clip = 6.0;

    // Subtle radar range rings
    c.stroke_circle_aa(cx, cy, size as f32 * 0.24, 1.0, [accent[0], accent[1], accent[2], 42]);
    c.stroke_circle_aa(cx, cy, size as f32 * 0.40, 1.0, [accent[0], accent[1], accent[2], 28]);

    // Unfolded local cells (oriented so world +Y is UP and +X is RIGHT)
    let tile_sz = (cell_px - 1.5).max(3.0) as i32;
    for cell in &mm.cells {
        let tx = cx + cell.dx * cell_px - tile_sz as f32 * 0.5;
        let ty = cy - cell.dy * cell_px - tile_sz as f32 * 0.5;
        if tx < x as f32 + pad_clip
            || ty < y as f32 + pad_clip
            || tx + tile_sz as f32 > (x + size) as f32 - pad_clip
            || ty + tile_sz as f32 > (y + size) as f32 - 14.0
        {
            continue;
        }
        let col = if cell.is_exit {
            [46, 216, 148, 168]
        } else if cell.is_open_sky {
            [56, 98, 138, 128]
        } else {
            [42, 60, 84, 136]
        };
        c.fill_rounded_rect(tx as i32, ty as i32, tile_sz, tile_sz, 2.0, col);
        c.stroke_rounded_rect(tx as i32, ty as i32, tile_sz, tile_sz, 2.0, 0.8, [96, 140, 180, 95]);
    }

    // NPC & entity radar blips
    for dot in &mm.dots {
        let dx = (cx + dot.dx * cell_px).clamp(x as f32 + 8.0, (x + size) as f32 - 8.0);
        let dy = (cy - dot.dy * cell_px).clamp(y as f32 + 8.0, (y + size) as f32 - 16.0);
        if dot.is_quest {
            c.fill_circle_aa(dx, dy, 5.2, [255, 212, 74, 88]);
        }
        c.fill_circle_aa(dx, dy, 3.0, [dot.color[0], dot.color[1], dot.color[2], 245]);
    }

    // Player center marker + facing direction needle
    let dir_x = mm.player_yaw.cos();
    let dir_y = -mm.player_yaw.sin();
    c.draw_line_aa(cx, cy, cx + dir_x * 11.0, cy + dir_y * 11.0, 2.0, [255, 255, 255, 240]);
    c.fill_circle_aa(cx, cy, 3.4, [255, 255, 255, 255]);
    c.stroke_circle_aa(cx, cy, 4.6, 1.2, [accent[0], accent[1], accent[2], 220]);

    // Footer caption
    let lbl = if mm.mirrored { "RADAR · FLIP" } else { "RADAR" };
    c.draw_text_centered(
        x + size / 2,
        y + size - UiCanvas::line_height(sub_s) - 3,
        lbl,
        sub_s,
        [188, 224, 248, 210],
        true,
    );
}

#[allow(clippy::too_many_arguments, reason = "positional HUD drawing helper over the UiCanvas calls it wraps")]
fn draw_glass_bar(
    c: &mut UiCanvas,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    frac: f32,
    left_col: [u8; 4],
    right_col: [u8; 4],
    label: &str,
    text_scale: i32,
) {
    let r = (h as f32) * 0.42;
    c.fill_rounded_rect(x, y, w, h, r, [12, 18, 28, 215]);
    c.stroke_rounded_rect(x, y, w, h, r, 1.0, [68, 92, 122, 160]);
    let fw = ((w - 2) as f32 * frac.clamp(0.0, 1.0)) as i32;
    if fw > 2 {
        c.fill_hgrad_rounded_rect(x + 1, y + 1, fw, h - 2, (r - 1.0).max(1.0), left_col, right_col);
    }
    let ty = y + (h - UiCanvas::line_height(text_scale)) / 2;
    c.draw_text_crisp(x + 6, ty, label, text_scale, [246, 250, 255, 248], true);
}

fn draw_interact_prompt(c: &mut UiCanvas, prompt: &UiInteractPrompt, s: i32) {
    let w = c.width as i32;
    let h = c.height as i32;
    let sub_s = (s - 1).max(1);
    let key_w = UiCanvas::measure_text(&prompt.key_hint, s) + 12 * s;
    let title_w = UiCanvas::measure_text(&prompt.label, s);
    let sub_w = UiCanvas::measure_text(&prompt.subtitle, sub_s);
    let pw = (key_w + title_w.max(sub_w) + 26 * s).min(w - 24 * s);
    let ph = 26 * s;
    let px = (w - pw) / 2;
    let py = h - 72 * s;

    c.draw_glass_panel(px, py, pw, ph, 7.0 * s as f32, prompt.accent, 212);
    // Illuminated keycap badge `[E]`
    let kx = px + 6 * s;
    let ky = py + 5 * s;
    let kh = ph - 10 * s;
    c.fill_rounded_rect(kx, ky, key_w, kh, 4.0 * s as f32, [prompt.accent[0], prompt.accent[1], prompt.accent[2], 230]);
    c.draw_text_centered(
        kx + key_w / 2,
        ky + (kh - UiCanvas::line_height(s)) / 2,
        &prompt.key_hint,
        s,
        [8, 14, 22, 255],
        false,
    );

    let tx = kx + key_w + 8 * s;
    c.draw_text_crisp(
        tx,
        py + 5 * s,
        &truncate_text_px(&prompt.label, pw - key_w - 20 * s, s),
        s,
        [248, 252, 255, 255],
        true,
    );
    if !prompt.subtitle.is_empty() {
        c.draw_text_crisp(
            tx,
            py + 15 * s,
            &truncate_text_px(&prompt.subtitle, pw - key_w - 20 * s, sub_s),
            sub_s,
            [176, 214, 238, 230],
            true,
        );
    }
}

// ============================================================================
// 2. RICH BRANCHING NPC DIALOGUE OVERLAY (PORTRAIT + BADGES + CHOICES)
// ============================================================================

struct DialogueLayout {
    panel: Rect,
    choice_rects: Vec<Rect>,
    close_rect: Rect,
}

fn dialogue_layout(w: i32, h: i32, s: i32, tree: &UiDialogueView) -> DialogueLayout {
    let pw = (w * 70 / 100).clamp(290 * s, 430 * s).min(w - 20 * s);
    let choice_h = 18 * s;
    let choice_gap = 4 * s;
    let choices_block =
        if tree.choices.is_empty() { 16 * s } else { tree.choices.len() as i32 * (choice_h + choice_gap) };
    let ph = (78 * s + choices_block).min(h - 30 * s);
    let px = (w - pw) / 2;
    let py = h - ph - 20 * s;

    let mut choice_rects = Vec::with_capacity(tree.choices.len());
    let cx = px + 14 * s;
    let cw = pw - 28 * s;
    let base_cy = py + 62 * s;
    for i in 0..tree.choices.len() {
        choice_rects.push(Rect { x: cx, y: base_cy + i as i32 * (choice_h + choice_gap), w: cw, h: choice_h });
    }
    let close_rect = Rect { x: px + pw - 24 * s, y: py + 8 * s, w: 16 * s, h: 14 * s };
    DialogueLayout { panel: Rect { x: px, y: py, w: pw, h: ph }, choice_rects, close_rect }
}

fn draw_branching_dialogue(c: &mut UiCanvas, tree: &UiDialogueView, selected: usize, s: i32) {
    let w = c.width as i32;
    let h = c.height as i32;
    let sub_s = (s - 1).max(1);
    let lay = dialogue_layout(w, h, s, tree);
    let p = lay.panel;

    c.draw_glass_panel(p.x, p.y, p.w, p.h, 8.0 * s as f32, tree.portrait_color, 224);

    // Left procedural NPC avatar portrait
    let port_sz = 44 * s;
    c.draw_npc_portrait(
        p.x + 12 * s,
        p.y + 10 * s,
        port_sz,
        tree.portrait_color,
        tree.disposition_color,
        &tree.role_label,
    );

    // Header: Speaker Name + Role / Faction / Disposition pills
    let hx = p.x + 12 * s + port_sz + 10 * s;
    let header_max_w = p.w - (hx - p.x) - 30 * s;
    c.draw_text_crisp(
        hx,
        p.y + 10 * s,
        &truncate_text_px(&tree.speaker_name, header_max_w, s),
        s,
        [252, 254, 255, 255],
        true,
    );

    let mut pill_x = hx;
    let pill_y = p.y + 20 * s;
    let role_w = c.draw_pill(
        pill_x,
        pill_y,
        &tree.role_label.to_ascii_uppercase(),
        sub_s,
        [
            (tree.portrait_color[0] as u16 / 4) as u8,
            (tree.portrait_color[1] as u16 / 4) as u8,
            (tree.portrait_color[2] as u16 / 4) as u8,
            220,
        ],
        [tree.portrait_color[0], tree.portrait_color[1], tree.portrait_color[2], 210],
        [242, 248, 255, 250],
    );
    pill_x += role_w + 4 * s;
    if !tree.faction.is_empty() && pill_x + 50 * s < p.x + p.w - 20 * s {
        let fw = c.draw_pill(
            pill_x,
            pill_y,
            &tree.faction,
            sub_s,
            [20, 28, 42, 210],
            [92, 118, 148, 170],
            [204, 222, 240, 240],
        );
        pill_x += fw + 4 * s;
    }
    if pill_x + 40 * s < p.x + p.w - 16 * s {
        c.draw_pill(
            pill_x,
            pill_y,
            &tree.disposition_label.to_ascii_uppercase(),
            sub_s,
            [18, 24, 34, 210],
            [
                tree.disposition_color[0],
                tree.disposition_color[1],
                tree.disposition_color[2],
                215,
            ],
            [
                tree.disposition_color[0],
                tree.disposition_color[1],
                tree.disposition_color[2],
                250,
            ],
        );
    }

    // Close button `[X]`
    c.fill_rounded_rect(
        lay.close_rect.x,
        lay.close_rect.y,
        lay.close_rect.w,
        lay.close_rect.h,
        3.0 * s as f32,
        [28, 36, 52, 210],
    );
    c.draw_text_centered(
        lay.close_rect.x + lay.close_rect.w / 2,
        lay.close_rect.y + 3 * s,
        "X",
        sub_s,
        [208, 224, 240, 230],
        false,
    );

    // Wrapped dialogue text beside portrait
    let body_y = p.y + 32 * s;
    let lines = wrap_text_px(&tree.body, header_max_w + 18 * s, sub_s);
    for (li, line) in lines.iter().take(3).enumerate() {
        c.draw_text_crisp(
            hx,
            body_y + li as i32 * (UiCanvas::line_height(sub_s) + 3 * sub_s),
            line,
            sub_s,
            [230, 238, 248, 245],
            true,
        );
    }

    // Interactive Choice Cards
    if tree.choices.is_empty() {
        c.draw_text_centered(
            p.x + p.w / 2,
            p.y + p.h - 16 * s,
            "[ENTER / E / CLICK] Continue",
            sub_s,
            [138, 218, 255, 235],
            true,
        );
    } else {
        for (i, (choice, rect)) in tree.choices.iter().zip(&lay.choice_rects).enumerate() {
            let is_sel = i == selected;
            let bg = if choice.locked {
                [24, 20, 26, 185]
            } else if is_sel {
                [
                    (tree.portrait_color[0] as u16 / 4 + 16) as u8,
                    (tree.portrait_color[1] as u16 / 4 + 26) as u8,
                    (tree.portrait_color[2] as u16 / 4 + 42) as u8,
                    228,
                ]
            } else {
                [14, 22, 34, 192]
            };
            let border = if choice.locked {
                [168, 78, 86, 175]
            } else if is_sel {
                [tree.portrait_color[0], tree.portrait_color[1], tree.portrait_color[2], 240]
            } else {
                [64, 88, 118, 145]
            };
            c.fill_rounded_rect(rect.x, rect.y, rect.w, rect.h, 4.5 * s as f32, bg);
            c.stroke_rounded_rect(rect.x, rect.y, rect.w, rect.h, 4.5 * s as f32, 1.2, border);

            // Numbered key badge `[1]`
            let num_str = format!("{}", i + 1);
            let badge_w = 13 * s;
            let badge_h = rect.h - 6 * s;
            let badge_bg = if is_sel && !choice.locked {
                [tree.portrait_color[0], tree.portrait_color[1], tree.portrait_color[2], 245]
            } else {
                [28, 40, 58, 220]
            };
            c.fill_rounded_rect(rect.x + 4 * s, rect.y + 3 * s, badge_w, badge_h, 3.0 * s as f32, badge_bg);
            c.draw_text_centered(
                rect.x + 4 * s + badge_w / 2,
                rect.y + (rect.h - UiCanvas::line_height(sub_s)) / 2,
                &num_str,
                sub_s,
                if is_sel && !choice.locked { [8, 14, 22, 255] } else { [214, 230, 248, 235] },
                false,
            );

            let label_col = if choice.locked {
                [168, 146, 152, 215]
            } else if is_sel {
                [255, 254, 240, 255]
            } else {
                [214, 228, 242, 238]
            };
            let right_reserve = if choice.requirement_hint.is_some() { 95 * s } else { 14 * s };
            let lbl = truncate_text_px(&choice.label, rect.w - badge_w - right_reserve, sub_s);
            c.draw_text_crisp(
                rect.x + badge_w + 10 * s,
                rect.y + (rect.h - UiCanvas::line_height(sub_s)) / 2,
                &lbl,
                sub_s,
                label_col,
                true,
            );

            if let Some(req) = &choice.requirement_hint {
                let tag = if choice.locked { format!("LOCKED: {req}") } else { format!("READY: {req}") };
                let tw = UiCanvas::measure_text(&tag, sub_s) + 12 * sub_s;
                c.draw_pill(
                    rect.x + rect.w - tw - 4 * s,
                    rect.y + 3 * s,
                    &tag,
                    sub_s,
                    if choice.locked { [58, 22, 28, 215] } else { [18, 56, 44, 215] },
                    if choice.locked { [224, 92, 102, 215] } else { [74, 232, 168, 215] },
                    if choice.locked { [252, 178, 184, 245] } else { [186, 252, 224, 250] },
                );
            }
        }

        // Bottom control hint strip
        c.draw_text_centered(
            p.x + p.w / 2,
            p.y + p.h - 11 * s,
            "[1-4 / CLICK] Select   [W/S] Highlight   [ENTER] Confirm   [ESC] Close",
            sub_s,
            [142, 184, 214, 200],
            false,
        );
    }
}

fn draw_simple_dialogue(c: &mut UiCanvas, speaker: &str, body: &str, s: i32) {
    let tree = UiDialogueView {
        npc_id: "system".into(),
        speaker_name: speaker.into(),
        speaker_title: "Transmission".into(),
        faction: "Manifold Net".into(),
        role_label: "Signal".into(),
        disposition_label: "Active".into(),
        disposition_color: [82, 224, 255],
        portrait_color: [74, 198, 255],
        body: body.into(),
        choices: Vec::new(),
        selected_choice: 0,
    };
    draw_branching_dialogue(c, &tree, 0, s);
}

/// Heading and subtitle of the Game Over / Victory panel: the game's `custom` text when set, else
/// the built-in ones.
fn status_modal_text<'a>(custom: &'a Option<StatusText>, heading: &'a str, sub: &'a str) -> (&'a str, &'a str) {
    match custom {
        Some(t) => (&t.title, &t.subtitle),
        None => (heading, sub),
    }
}

/// Glass panel in the middle of the screen with a large `heading` and a smaller `sub` line, both
/// truncated to the panel's width. An empty `sub` draws the heading alone.
fn draw_status_modal(c: &mut UiCanvas, heading: &str, sub: &str, accent: [u8; 3], s: i32) {
    let w = c.width as i32;
    let h = c.height as i32;
    let sub_s = (s - 1).max(1);
    let pw = (w * 56 / 100).clamp(240 * s, 360 * s);
    let ph = 52 * s;
    let px = (w - pw) / 2;
    let py = (h - ph) / 2;
    c.draw_glass_panel(px, py, pw, ph, 8.0 * s as f32, accent, 228);
    c.draw_text_centered(
        w / 2,
        py + 12 * s,
        &truncate_text_px(heading, pw - 20 * s, s + 1),
        s + 1,
        [252, 254, 255, 255],
        true,
    );
    c.draw_text_centered(
        w / 2,
        py + 32 * s,
        &truncate_text_px(sub, pw - 20 * s, sub_s),
        sub_s,
        [218, 232, 246, 235],
        true,
    );
}

// ============================================================================
// 3. INTERACTIVE GLASSMORPHIC MENUS (PAUSE, CODEX, LEVELS, SETTINGS, CONTROLS)
// ============================================================================

fn pause_button_rects(w: i32, h: i32, s: i32) -> [Rect; 8] {
    let mw = (360 * s).min(w - 24 * s);
    let mh = 188 * s;
    let mx = (w - mw) / 2;
    let my = (h - mh) / 2;
    let bw = (mw * 50 / 100) - 14 * s;
    let bx = mx + 12 * s;
    let mut rects = [Rect { x: 0, y: 0, w: 0, h: 0 }; 8];
    for (i, slot) in rects.iter_mut().enumerate() {
        *slot = Rect { x: bx, y: my + (32 + i as i32 * 18) * s, w: bw, h: 15 * s };
    }
    rects
}

/// Pause-menu label for the Level Manager entry, with the real number of levels.
fn level_manager_label(levels: usize) -> String {
    match levels {
        0 => "Level Manager".to_string(),
        1 => "Level Manager (1 World)".to_string(),
        n => format!("Level Manager ({n} Worlds)"),
    }
}

fn draw_pause_menu(c: &mut UiCanvas, ctx: &UiRenderContext, selected: usize, s: i32) {
    let w = c.width as i32;
    let h = c.height as i32;
    let sub_s = (s - 1).max(1);
    let mw = (360 * s).min(w - 24 * s);
    let mh = 188 * s;
    let mx = (w - mw) / 2;
    let my = (h - mh) / 2;

    c.draw_glass_panel(mx, my, mw, mh, 9.0 * s as f32, [74, 206, 255], 232);
    c.draw_text_crisp(mx + 14 * s, my + 10 * s, "MANIFOLD ENGINE", s, [246, 252, 255, 255], true);
    c.draw_pill(
        mx + 114 * s,
        my + 8 * s,
        "PAUSED",
        sub_s,
        [24, 52, 76, 220],
        [82, 208, 255, 220],
        [182, 240, 255, 250],
    );

    let world_label = level_manager_label(ctx.levels.len());
    let items: [(&str, &str); 8] = [
        ("Resume World", "ESC"),
        ("Quest & NPC Codex", "TAB"),
        (world_label.as_str(), ""),
        ("Audio & Ray-Tracing Settings", ""),
        ("Controls & Engine Inspector", ""),
        ("Save Checkpoint", "F5"),
        ("Restore Checkpoint", "F9"),
        ("Quit to Desktop", ""),
    ];
    let rects = pause_button_rects(w, h, s);
    for (i, ((label, hint), rect)) in items.iter().zip(&rects).enumerate() {
        let is_sel = i == selected;
        let bg = if is_sel { [32, 92, 146, 226] } else { [14, 22, 34, 175] };
        let border = if is_sel { [102, 218, 255, 240] } else { [56, 78, 106, 130] };
        c.fill_rounded_rect(rect.x, rect.y, rect.w, rect.h, 4.0 * s as f32, bg);
        c.stroke_rounded_rect(rect.x, rect.y, rect.w, rect.h, 4.0 * s as f32, 1.1, border);
        if is_sel {
            c.fill_rounded_rect(rect.x + 2 * s, rect.y + 3 * s, 2 * s, rect.h - 6 * s, s as f32, [130, 236, 255, 255]);
        }
        c.draw_text_crisp(
            rect.x + 8 * s,
            rect.y + (rect.h - UiCanvas::line_height(sub_s)) / 2,
            label,
            sub_s,
            if is_sel { [255, 254, 242, 255] } else { [208, 222, 238, 235] },
            true,
        );
        if !hint.is_empty() {
            let hw = UiCanvas::measure_text(hint, sub_s);
            c.draw_text_crisp(
                rect.x + rect.w - hw - 6 * s,
                rect.y + (rect.h - UiCanvas::line_height(sub_s)) / 2,
                hint,
                sub_s,
                [140, 198, 235, 200],
                false,
            );
        }
    }

    // Right Session Telemetry Card
    let rx = mx + mw / 2 + 4 * s;
    let rw = mw / 2 - 16 * s;
    let ry = my + 32 * s;
    let rh = mh - 46 * s;
    c.fill_rounded_rect(rx, ry, rw, rh, 6.0 * s as f32, [10, 16, 26, 205]);
    c.stroke_rounded_rect(rx, ry, rw, rh, 6.0 * s as f32, 1.0, [68, 102, 138, 155]);

    c.draw_text_crisp(rx + 8 * s, ry + 8 * s, "SESSION OVERVIEW", sub_s, [118, 218, 255, 240], true);
    let mins = (ctx.elapsed_secs as u32) / 60;
    let secs = (ctx.elapsed_secs as u32) % 60;
    let active_q = ctx.quests.iter().filter(|q| !q.completed).count();
    let done_q = ctx.quests.iter().filter(|q| q.completed).count();
    let talked_npcs = ctx.npcs.iter().filter(|n| n.talked).count();

    let rows = [
        format!("World: {}", truncate_text_px(&ctx.title, rw - 42 * s, sub_s)),
        format!("Session Time: {mins:02}:{secs:02}"),
        format!("Health: {:.0}/{:.0} HP", ctx.health, ctx.max_health),
        format!("NPCs Met: {talked_npcs}/{}", ctx.npcs.len()),
        format!("Quests: {done_q} done · {active_q} active"),
        format!("Items Held: {}", ctx.items.len()),
        format!("RT Quality: {}", ctx.settings.ray_quality_label),
        format!("Upscaler: {}", truncate_text_px(&ctx.settings.upscaler_label, rw - 52 * s, sub_s)),
        format!(
            "Assets: {} GLB · {} PBR · {} WAV",
            ctx.asset_stats.meshes, ctx.asset_stats.materials, ctx.asset_stats.audio_clips
        ),
    ];
    for (i, line) in rows.iter().enumerate() {
        c.draw_text_crisp(
            rx + 8 * s,
            ry + (22 + i as i32 * 12) * s,
            &truncate_text_px(line, rw - 14 * s, sub_s),
            sub_s,
            if i == 0 { [248, 252, 255, 250] } else { [196, 214, 234, 232] },
            true,
        );
    }
}

fn codex_tab_rects(w: i32, h: i32, s: i32) -> [Rect; 3] {
    let mw = (410 * s).min(w - 24 * s);
    let mh = (224 * s).min(h - 24 * s);
    let mx = (w - mw) / 2;
    let my = (h - mh) / 2;
    [
        Rect { x: mx + 12 * s, y: my + 26 * s, w: 118 * s, h: 15 * s },
        Rect { x: mx + 136 * s, y: my + 26 * s, w: 118 * s, h: 15 * s },
        Rect { x: mx + mw - 56 * s, y: my + 8 * s, w: 44 * s, h: 14 * s },
    ]
}

/// `(items visible at once, items per row)` for a Codex tab: 4 quest cards, or 6 NPC cards
/// in two columns.
fn codex_window(tab: usize) -> (usize, usize) {
    if tab == 0 { (4, 1) } else { (6, 2) }
}

/// Card rectangles of the visible Codex items as `(item index, rect)`, starting at `scroll`.
fn codex_item_rects(w: i32, h: i32, s: i32, tab: usize, count: usize, scroll: usize) -> Vec<(usize, Rect)> {
    let mw = (410 * s).min(w - 24 * s);
    let mh = (224 * s).min(h - 24 * s);
    let mx = (w - mw) / 2;
    let my = (h - mh) / 2;
    let body_x = mx + 12 * s;
    let body_y = my + 48 * s;
    let body_w = mw - 24 * s;
    let (visible, per_row) = codex_window(tab);
    let first = scroll.min(count.saturating_sub(1));
    (first..count.min(first + visible))
        .map(|i| {
            let slot = (i - first) as i32;
            let rect = if per_row == 1 {
                Rect { x: body_x, y: body_y + slot * 34 * s, w: body_w, h: 30 * s }
            } else {
                let gap = 6 * s;
                let card_w = (body_w - gap) / 2;
                let card_h = 46 * s;
                Rect {
                    x: body_x + (slot % 2) * (card_w + gap),
                    y: body_y + (slot / 2) * (card_h + gap),
                    w: card_w,
                    h: card_h,
                }
            };
            (i, rect)
        })
        .collect()
}

fn draw_codex_screen(c: &mut UiCanvas, ctx: &UiRenderContext, tab: usize, selected: usize, scroll: usize, s: i32) {
    let w = c.width as i32;
    let h = c.height as i32;
    let sub_s = (s - 1).max(1);
    let mw = (410 * s).min(w - 24 * s);
    let mh = (224 * s).min(h - 24 * s);
    let mx = (w - mw) / 2;
    let my = (h - mh) / 2;

    c.draw_glass_panel(mx, my, mw, mh, 9.0 * s as f32, [96, 224, 200], 234);
    c.draw_text_crisp(mx + 14 * s, my + 10 * s, "QUEST JOURNAL & NPC CODEX", s, [246, 254, 255, 255], true);

    let tabs = codex_tab_rects(w, h, s);
    for (ti, title) in ["QUESTS & INVENTORY", "NPC DIRECTORY"].iter().enumerate() {
        let r = tabs[ti];
        let active = tab == ti;
        c.fill_rounded_rect(
            r.x,
            r.y,
            r.w,
            r.h,
            4.0 * s as f32,
            if active { [34, 108, 128, 232] } else { [16, 24, 36, 185] },
        );
        c.stroke_rounded_rect(
            r.x,
            r.y,
            r.w,
            r.h,
            4.0 * s as f32,
            1.1,
            if active { [98, 236, 212, 240] } else { [62, 86, 114, 140] },
        );
        c.draw_text_centered(
            r.x + r.w / 2,
            r.y + (r.h - UiCanvas::line_height(sub_s)) / 2,
            title,
            sub_s,
            if active { [252, 255, 252, 255] } else { [184, 206, 224, 220] },
            true,
        );
    }

    // Close pill
    let cr = tabs[2];
    c.fill_rounded_rect(cr.x, cr.y, cr.w, cr.h, 4.0 * s as f32, [28, 38, 54, 215]);
    c.draw_text_centered(cr.x + cr.w / 2, cr.y + 3 * s, "[TAB] CLOSE", sub_s, [186, 224, 245, 235], false);

    let body_x = mx + 12 * s;
    let body_y = my + 48 * s;
    let body_w = mw - 24 * s;

    // Scroll position when the tab holds more than fits.
    let count = if tab == 0 { ctx.quests.len() } else { ctx.npcs.len() };
    let rects = codex_item_rects(w, h, s, tab, count, scroll);
    if let (Some((first, _)), Some((last, _))) = (rects.first(), rects.last())
        && (*first > 0 || last + 1 < count)
    {
        let more = format!("{}-{} of {} [UP/DOWN]", first + 1, last + 1, count);
        let tw = UiCanvas::measure_text(&more, sub_s);
        c.draw_text_crisp(mx + mw - tw - 14 * s, my + 31 * s, &more, sub_s, [152, 198, 228, 215], false);
    }

    if tab == 0 {
        // Tab 0: Quests & Inventory
        if ctx.quests.is_empty() {
            c.fill_rounded_rect(body_x, body_y, body_w, 34 * s, 6.0 * s as f32, [12, 18, 28, 190]);
            c.draw_text_crisp(
                body_x + 10 * s,
                body_y + 12 * s,
                "No quests logged yet. Speak with NPCs marked with a gold quest star [E]!",
                sub_s,
                [192, 212, 232, 225],
                true,
            );
        } else {
            for &(qi, r) in &rects {
                let q = &ctx.quests[qi];
                let qy = r.y;
                let accent = if q.completed { [64, 232, 158] } else { [252, 204, 78] };
                let is_sel = qi == selected && count > 1;
                c.fill_rounded_rect(
                    body_x,
                    qy,
                    body_w,
                    30 * s,
                    5.0 * s as f32,
                    if is_sel { [22, 40, 60, 225] } else { [12, 20, 32, 205] },
                );
                c.stroke_rounded_rect(
                    body_x,
                    qy,
                    body_w,
                    30 * s,
                    5.0 * s as f32,
                    if is_sel { 2.0 } else { 1.1 },
                    [accent[0], accent[1], accent[2], if is_sel { 255 } else { 190 }],
                );
                c.fill_rounded_rect(
                    body_x + 3 * s,
                    qy + 4 * s,
                    2 * s,
                    22 * s,
                    s as f32,
                    [accent[0], accent[1], accent[2], 245],
                );

                c.draw_text_crisp(
                    body_x + 10 * s,
                    qy + 5 * s,
                    &truncate_text_px(&q.title, body_w - 86 * s, sub_s),
                    sub_s,
                    [250, 254, 255, 255],
                    true,
                );
                c.draw_text_crisp(
                    body_x + 10 * s,
                    qy + 17 * s,
                    &truncate_text_px(&q.objective, body_w - 20 * s, sub_s),
                    sub_s,
                    [174, 214, 238, 230],
                    true,
                );
                let badge = if q.completed { "COMPLETED" } else { "ACTIVE" };
                let bw = UiCanvas::measure_text(badge, sub_s) + 12 * sub_s;
                c.draw_pill(
                    body_x + body_w - bw - 6 * s,
                    qy + 4 * s,
                    badge,
                    sub_s,
                    if q.completed { [20, 56, 44, 220] } else { [58, 46, 18, 220] },
                    [accent[0], accent[1], accent[2], 220],
                    [accent[0], accent[1], accent[2], 255],
                );
            }
        }

        // Inventory Strip at bottom of Tab 0
        let inv_y = my + mh - 42 * s;
        c.fill_rounded_rect(body_x, inv_y, body_w, 28 * s, 5.0 * s as f32, [12, 18, 28, 205]);
        c.stroke_rounded_rect(body_x, inv_y, body_w, 28 * s, 5.0 * s as f32, 1.0, [88, 120, 152, 150]);
        c.draw_text_crisp(
            body_x + 8 * s,
            inv_y + 5 * s,
            "COLLECTED ITEMS & KEYCARDS",
            sub_s,
            [252, 218, 108, 240],
            true,
        );
        let inv_line = if ctx.items.is_empty() {
            "None collected in this world yet.".to_string()
        } else {
            ctx.items.join("  ·  ")
        };
        c.draw_text_crisp(
            body_x + 8 * s,
            inv_y + 16 * s,
            &truncate_text_px(&inv_line, body_w - 16 * s, sub_s),
            sub_s,
            [224, 236, 248, 235],
            true,
        );
    } else {
        // Tab 1: Live NPC Directory (2-column grid of NPC portrait cards!)
        if ctx.npcs.is_empty() {
            c.draw_text_crisp(
                body_x + 8 * s,
                body_y + 10 * s,
                "No NPCs present in this world.",
                sub_s,
                [190, 210, 230, 225],
                true,
            );
        } else {
            for &(ni, r) in &rects {
                let npc = &ctx.npcs[ni];
                let (cx, cy, card_w, card_h) = (r.x, r.y, r.w, r.h);
                let is_sel = ni == selected && count > 1;
                c.fill_rounded_rect(
                    cx,
                    cy,
                    card_w,
                    card_h,
                    5.0 * s as f32,
                    if is_sel { [22, 38, 58, 228] } else { [12, 20, 32, 212] },
                );
                c.stroke_rounded_rect(
                    cx,
                    cy,
                    card_w,
                    card_h,
                    5.0 * s as f32,
                    if is_sel { 2.0 } else { 1.1 },
                    [
                        npc.portrait_color[0],
                        npc.portrait_color[1],
                        npc.portrait_color[2],
                        if is_sel { 255 } else { 185 },
                    ],
                );

                let psz = 34 * s;
                c.draw_npc_portrait(
                    cx + 6 * s,
                    cy + 6 * s,
                    psz,
                    npc.portrait_color,
                    npc.disposition_color,
                    &npc.role_label,
                );

                let tx = cx + 6 * s + psz + 7 * s;
                let tw = card_w - (tx - cx) - 6 * s;
                c.draw_text_crisp(
                    tx,
                    cy + 6 * s,
                    &truncate_text_px(&npc.name, tw, sub_s),
                    sub_s,
                    [250, 254, 255, 255],
                    true,
                );
                c.draw_text_crisp(
                    tx,
                    cy + 16 * s,
                    &truncate_text_px(&format!("{} · {}", npc.role_label, npc.faction), tw, sub_s),
                    sub_s,
                    [npc.portrait_color[0], npc.portrait_color[1], npc.portrait_color[2], 235],
                    true,
                );
                let dist_str = npc.distance_cells.map(|d| format!("{d:.1}m")).unwrap_or_else(|| "remote".into());
                let status_str =
                    format!("{} · {} · {}", npc.behavior_label, dist_str, if npc.talked { "MET" } else { "NEW" });
                c.draw_text_crisp(
                    tx,
                    cy + 28 * s,
                    &truncate_text_px(&status_str, tw, sub_s),
                    sub_s,
                    [182, 206, 228, 220],
                    true,
                );
            }
        }
    }

    c.draw_text_centered(
        mx + mw / 2,
        my + mh - 11 * s,
        "[LEFT/RIGHT or CLICK] Switch Tab   [TAB / ESC] Return to World",
        sub_s,
        [146, 196, 222, 205],
        false,
    );
}

/// Rectangles of the visible Level Manager rows as `(level index, rect)`, starting at `scroll`.
fn level_row_rects(w: i32, h: i32, s: i32, count: usize, scroll: usize) -> Vec<(usize, Rect)> {
    let shown = count.clamp(1, LEVEL_ROWS_VISIBLE);
    let mw = (360 * s).min(w - 24 * s);
    let mh = (56 + shown as i32 * 18) * s;
    let mx = (w - mw) / 2;
    let my = (h - mh) / 2;
    let first = scroll.min(count.saturating_sub(LEVEL_ROWS_VISIBLE));
    (first..count.min(first + LEVEL_ROWS_VISIBLE))
        .enumerate()
        .map(|(row, i)| (i, Rect { x: mx + 12 * s, y: my + (30 + row as i32 * 18) * s, w: mw - 24 * s, h: 15 * s }))
        .collect()
}

fn level_back_rect(w: i32, h: i32, s: i32, count: usize) -> Rect {
    let shown = count.clamp(1, LEVEL_ROWS_VISIBLE);
    let mw = (360 * s).min(w - 24 * s);
    let mh = (56 + shown as i32 * 18) * s;
    let mx = (w - mw) / 2;
    let my = (h - mh) / 2;
    Rect { x: mx + 12 * s, y: my + mh - 20 * s, w: 96 * s, h: 14 * s }
}

fn draw_level_select(c: &mut UiCanvas, ctx: &UiRenderContext, selected: usize, scroll: usize, s: i32) {
    let w = c.width as i32;
    let h = c.height as i32;
    let sub_s = (s - 1).max(1);
    let shown = ctx.levels.len().clamp(1, LEVEL_ROWS_VISIBLE);
    let mw = (360 * s).min(w - 24 * s);
    let mh = (56 + shown as i32 * 18) * s;
    let mx = (w - mw) / 2;
    let my = (h - mh) / 2;

    c.draw_glass_panel(mx, my, mw, mh, 9.0 * s as f32, [88, 208, 255], 234);
    c.draw_text_crisp(
        mx + 14 * s,
        my + 10 * s,
        &format!("LEVEL MANAGER ({} WORLDS)", ctx.levels.len()),
        s,
        [246, 252, 255, 255],
        true,
    );

    let rects = level_row_rects(w, h, s, ctx.levels.len(), scroll);
    if let (Some((first, _)), Some((last, _))) = (rects.first(), rects.last()) {
        // Scroll hints when the playlist is longer than the visible list.
        let more = match (*first > 0, *last + 1 < ctx.levels.len()) {
            (true, true) => Some(format!("{}-{} of {} [UP/DOWN]", first + 1, last + 1, ctx.levels.len())),
            (true, false) | (false, true) => Some(format!("{}-{} of {}", first + 1, last + 1, ctx.levels.len())),
            (false, false) => None,
        };
        if let Some(more) = more {
            let tw = UiCanvas::measure_text(&more, sub_s);
            c.draw_text_crisp(mx + mw - tw - 14 * s, my + 12 * s, &more, sub_s, [152, 198, 228, 215], false);
        }
    }
    for (i, rect) in rects {
        let lvl = &ctx.levels[i];
        let rect = &rect;
        let is_sel = i == selected;
        c.fill_rounded_rect(
            rect.x,
            rect.y,
            rect.w,
            rect.h,
            4.0 * s as f32,
            if is_sel { [34, 98, 152, 228] } else { [14, 22, 34, 180] },
        );
        c.stroke_rounded_rect(
            rect.x,
            rect.y,
            rect.w,
            rect.h,
            4.0 * s as f32,
            1.1,
            if is_sel { [108, 224, 255, 240] } else { [56, 78, 108, 130] },
        );
        let prefix = if lvl.is_current { "> " } else { "  " };
        let title_str = truncate_text_px(&format!("{prefix}{}. {}", i + 1, lvl.title), rect.w - 86 * s, sub_s);
        c.draw_text_crisp(
            rect.x + 6 * s,
            rect.y + (rect.h - UiCanvas::line_height(sub_s)) / 2,
            &title_str,
            sub_s,
            if is_sel { [255, 254, 240, 255] } else { [210, 224, 240, 235] },
            true,
        );

        let mode_col = if lvl.mode_label.contains("Non") {
            [224, 114, 255]
        } else if lvl.mode_label.contains("Hybrid") {
            [252, 198, 78]
        } else {
            [68, 222, 168]
        };
        let badge = lvl.mode_label.to_ascii_uppercase();
        let bw = UiCanvas::measure_text(&badge, sub_s) + 12 * sub_s;
        c.draw_pill(
            rect.x + rect.w - bw - 4 * s,
            rect.y + 2 * s,
            &badge,
            sub_s,
            [18, 26, 38, 210],
            [mode_col[0], mode_col[1], mode_col[2], 210],
            [mode_col[0], mode_col[1], mode_col[2], 250],
        );
    }

    let back = level_back_rect(w, h, s, ctx.levels.len());
    c.draw_text_crisp(
        back.x,
        back.y + 3 * s,
        "[ESC] Back   [ENTER / CLICK] Load World",
        sub_s,
        [152, 198, 228, 215],
        false,
    );
}

struct SettingsLayout {
    panel: Rect,
    row_rects: Vec<Rect>,
    slider_tracks: [Rect; 5],
}

fn settings_layout(w: i32, h: i32, s: i32) -> SettingsLayout {
    let mw = (368 * s).min(w - 24 * s);
    let mh = (232 * s).min(h - 20 * s);
    let mx = (w - mw) / 2;
    let my = (h - mh) / 2;
    let row_h = 14 * s;
    let row_step = 15 * s;
    let mut row_rects = Vec::with_capacity(13);
    let mut slider_tracks = [Rect { x: 0, y: 0, w: 0, h: 0 }; 5];
    for i in 0..13 {
        let r = Rect { x: mx + 12 * s, y: my + 26 * s + i as i32 * row_step, w: mw - 24 * s, h: row_h };
        // The first five rows are the sliders.
        if let Some(track) = slider_tracks.get_mut(i) {
            *track = Rect { x: r.x + r.w - 134 * s, y: r.y + 4 * s, w: 94 * s, h: 6 * s };
        }
        row_rects.push(r);
    }
    SettingsLayout { panel: Rect { x: mx, y: my, w: mw, h: mh }, row_rects, slider_tracks }
}

fn draw_settings_menu(c: &mut UiCanvas, st: &UiSettingsSnapshot, selected: usize, s: i32) {
    let w = c.width as i32;
    let h = c.height as i32;
    let sub_s = (s - 1).max(1);
    let lay = settings_layout(w, h, s);
    let p = lay.panel;

    c.draw_glass_panel(p.x, p.y, p.w, p.h, 9.0 * s as f32, [82, 206, 255], 234);
    c.draw_text_crisp(p.x + 14 * s, p.y + 9 * s, "AUDIO CENTER & RAY-TRACING SETTINGS", s, [246, 252, 255, 255], true);

    let slider_names = [
        "Master Bus Volume",
        "Music Soundtrack Bus",
        "Ambience Beds Bus",
        "Spatial SFX Bus",
        "UI & Dialogue Stingers",
    ];
    let toggle_rows: [(&str, String); 8] = [
        ("Ray-Tracing Quality", st.ray_quality_label.clone()),
        ("Upscaler Mode", st.upscaler_label.clone()),
        ("Quality Preset", st.preset_label.clone()),
        ("Debug G-Buffer View", st.debug_view_label.clone()),
        ("Post-Process Profile", st.post_profile_label.clone()),
        ("Radar Minimap HUD", if st.show_minimap { "Enabled".into() } else { "Hidden".into() }),
        ("FPS & BGM Telemetry", if st.show_telemetry { "Enabled".into() } else { "Hidden".into() }),
        ("Back to Pause Menu", "[ESC]".into()),
    ];

    for (i, rect) in lay.row_rects.iter().enumerate() {
        let is_sel = i == selected;
        c.fill_rounded_rect(
            rect.x,
            rect.y,
            rect.w,
            rect.h,
            3.5 * s as f32,
            if is_sel { [30, 88, 140, 224] } else { [14, 22, 34, 168] },
        );
        c.stroke_rounded_rect(
            rect.x,
            rect.y,
            rect.w,
            rect.h,
            3.5 * s as f32,
            1.0,
            if is_sel { [104, 220, 255, 238] } else { [54, 76, 102, 120] },
        );

        let ty = rect.y + (rect.h - UiCanvas::line_height(sub_s)) / 2;
        if i < 5 {
            c.draw_text_crisp(
                rect.x + 8 * s,
                ty,
                slider_names[i],
                sub_s,
                if is_sel { [255, 254, 240, 255] } else { [210, 224, 240, 235] },
                true,
            );
            let tr = lay.slider_tracks[i];
            let frac = (st.bus_volumes[i] / 1.5).clamp(0.0, 1.0);
            c.fill_rounded_rect(tr.x, tr.y, tr.w, tr.h, 3.0 * s as f32, [10, 16, 26, 225]);
            let fw = (tr.w as f32 * frac) as i32;
            if fw > 2 {
                c.fill_hgrad_rounded_rect(
                    tr.x,
                    tr.y,
                    fw,
                    tr.h,
                    3.0 * s as f32,
                    [48, 162, 238, 240],
                    [102, 236, 255, 250],
                );
            }
            // Glowing draggable knob
            let kx = tr.x as f32 + tr.w as f32 * frac;
            let ky = tr.y as f32 + tr.h as f32 * 0.5;
            c.fill_circle_aa(kx, ky, 4.2 * s as f32, [246, 252, 255, 255]);
            c.stroke_circle_aa(kx, ky, 4.2 * s as f32, 1.2, [74, 206, 255, 240]);

            let pct = format!("{:3.0}%", st.bus_volumes[i] * 100.0);
            c.draw_text_crisp(tr.x + tr.w + 8 * s, ty, &pct, sub_s, [182, 232, 255, 245], true);
        } else {
            let (lbl, val) = &toggle_rows[i - 5];
            c.draw_text_crisp(
                rect.x + 8 * s,
                ty,
                lbl,
                sub_s,
                if is_sel { [255, 254, 240, 255] } else { [210, 224, 240, 235] },
                true,
            );
            let vw = UiCanvas::measure_text(val, sub_s);
            c.draw_text_crisp(
                rect.x + rect.w - vw - 8 * s,
                ty,
                val,
                sub_s,
                if i == 12 { [152, 198, 228, 220] } else { [118, 236, 212, 250] },
                true,
            );
        }
    }
}

fn draw_controls_inspector(c: &mut UiCanvas, ctx: &UiRenderContext, rows: &[(String, String)], s: i32) {
    let w = c.width as i32;
    let h = c.height as i32;
    let sub_s = (s - 1).max(1);
    let mw = (400 * s).min(w - 24 * s);
    let mh = (214 * s).min(h - 24 * s);
    let mx = (w - mw) / 2;
    let my = (h - mh) / 2;

    c.draw_glass_panel(mx, my, mw, mh, 9.0 * s as f32, [118, 196, 255], 234);
    c.draw_text_crisp(mx + 14 * s, my + 10 * s, "CONTROLS & ENGINE ASSET INSPECTOR", s, [246, 252, 255, 255], true);

    let bindings = [
        ("W A S D", "Move / Strafe"),
        ("SPACE / SHIFT / C", "Jump / Sprint / Crouch"),
        ("E / 1-4", "Talk to NPC / Pick Choice"),
        ("TAB", "Quest Journal & NPC Codex"),
        ("LMB / RMB", "Fire Plasma / Throw Prop"),
        ("F / Q", "Flashlight / Floor Marker"),
        ("F1 - F4", "Debug / RT / Upscaler / Preset"),
        ("F5 / F9", "Save / Restore Checkpoint"),
        ("F6 / F7 / F8", "Next / Prev / Hot-Reload World"),
        ("M / F11 / ESC", "Mute BGM / Fullscreen / Pause"),
    ];
    let lx = mx + 14 * s;
    let mut y = my + 30 * s;
    let rx = mx + mw * 58 / 100;
    c.draw_text_crisp(lx, y, "KEYBINDINGS (REMAPPABLE IN controls.toml)", sub_s, [120, 220, 255, 240], true);
    y += 14 * s;
    if rows.is_empty() {
        for (k, desc) in bindings {
            c.draw_text_crisp(lx, y, k, sub_s, [252, 220, 114, 245], true);
            c.draw_text_crisp(lx + 96 * s, y, desc, sub_s, [216, 228, 242, 235], true);
            y += 14 * s;
        }
    } else {
        // The loaded controls map, in two columns.
        let step = 9 * s;
        let bottom = my + mh - 20 * s;
        let per_col = ((bottom - y) / step).max(1) as usize;
        let col_w = (rx - lx - 8 * s) / 2;
        let key_w = col_w * 46 / 100;
        for (i, (keys, action)) in rows.iter().enumerate().take(per_col * 2) {
            let cx = lx + (i / per_col) as i32 * (col_w + 4 * s);
            let cy = y + (i % per_col) as i32 * step;
            let k = truncate_text_px(keys, key_w - 4 * s, sub_s);
            c.draw_text_crisp(cx, cy, &k, sub_s, [252, 220, 114, 245], true);
            let d = truncate_text_px(action, col_w - key_w - 4 * s, sub_s);
            c.draw_text_crisp(cx + key_w, cy, &d, sub_s, [216, 228, 242, 235], true);
        }
    }

    // Right column: Asset Library & Live Engine Inspector card
    let rw = mx + mw - rx - 14 * s;
    let ry = my + 30 * s;
    let rh = mh - 50 * s;
    c.fill_rounded_rect(rx, ry, rw, rh, 6.0 * s as f32, [10, 16, 26, 205]);
    c.stroke_rounded_rect(rx, ry, rw, rh, 6.0 * s as f32, 1.0, [74, 118, 158, 165]);
    c.draw_text_crisp(rx + 8 * s, ry + 8 * s, "STARTER CONTENT & RHI", sub_s, [108, 238, 206, 245], true);

    let stats = [
        format!("3D .glb Models : {}", ctx.asset_stats.meshes),
        format!("PBR Materials  : {}", ctx.asset_stats.materials),
        format!("Audio Clips    : {}", ctx.asset_stats.audio_clips),
        format!("World Cells    : {}", ctx.asset_stats.cells),
        format!("Active NPCs    : {}", ctx.asset_stats.npcs_in_level),
        format!("3D Actors      : {}", ctx.asset_stats.active_actors),
        format!("Ray Quality    : {}", ctx.settings.ray_quality_label),
        format!("Upscaler       : {}", truncate_text_px(&ctx.settings.upscaler_label, rw - 64 * s, sub_s)),
        format!("Post Profile   : {}", ctx.settings.post_profile_label),
    ];
    for (i, line) in stats.iter().enumerate() {
        c.draw_text_crisp(
            rx + 8 * s,
            ry + (24 + i as i32 * 14) * s,
            &truncate_text_px(line, rw - 14 * s, sub_s),
            sub_s,
            [208, 224, 242, 238],
            true,
        );
    }

    c.draw_text_centered(
        mx + mw / 2,
        my + mh - 12 * s,
        "[ESC / ENTER / CLICK] Back to Pause Menu",
        sub_s,
        [152, 198, 228, 215],
        false,
    );
}

// ============================================================================
// 4. GAME-DEFINED HUD ELEMENTS (`UiRenderContext::custom`)
// ============================================================================

/// Layout units to pixels: a value that is not finite becomes 0, and huge values saturate.
fn layout_px(v: f32, unit: f32) -> i32 {
    let p = v * unit;
    if p.is_finite() { p as i32 } else { 0 }
}

/// Top-left corner of a `bw` x `bh` box placed against `anchor`, moved by `offset` (layout
/// units: pixels at a 720-pixel-high canvas).
fn anchored_box(anchor: UiAnchor, offset: [f32; 2], bw: i32, bh: i32, w: i32, h: i32, s: i32) -> (i32, i32) {
    let unit = h as f32 / 720.0;
    let pad = 10 * s;
    let x = match anchor {
        UiAnchor::TopLeft | UiAnchor::CenterLeft | UiAnchor::BottomLeft => pad,
        UiAnchor::TopCenter | UiAnchor::Center | UiAnchor::BottomCenter => (w - bw) / 2,
        UiAnchor::TopRight | UiAnchor::CenterRight | UiAnchor::BottomRight => w - pad - bw,
    };
    let y = match anchor {
        UiAnchor::TopLeft | UiAnchor::TopCenter | UiAnchor::TopRight => pad,
        UiAnchor::CenterLeft | UiAnchor::Center | UiAnchor::CenterRight => (h - bh) / 2,
        UiAnchor::BottomLeft | UiAnchor::BottomCenter | UiAnchor::BottomRight => h - pad - bh,
    };
    // Keep far-off-screen positions in a range where later `x + width` sums cannot overflow;
    // pixels outside the canvas are clipped when drawn.
    const LIMIT: i32 = 1 << 24;
    (
        x.saturating_add(layout_px(offset[0], unit)).clamp(-LIMIT, LIMIT),
        y.saturating_add(layout_px(offset[1], unit)).clamp(-LIMIT, LIMIT),
    )
}

fn lighten(c: [u8; 3], amount: u8) -> [u8; 3] {
    [
        c[0].saturating_add(amount),
        c[1].saturating_add(amount),
        c[2].saturating_add(amount),
    ]
}

/// Bounds of a game element on a `w x h` overlay (measured with [`draw_custom_element`]'s own
/// layout), `None` when it draws nothing there.
fn custom_element_rect(el: &UiCustomElement, w: i32, h: i32, s: i32) -> Option<Rect> {
    painted_rect(w, h, |c| draw_custom_element(c, el, s))
}

fn draw_custom_element(c: &mut UiCanvas, el: &UiCustomElement, s: i32) {
    let w = c.width as i32;
    let h = c.height as i32;
    let sub_s = (s - 1).max(1);
    let unit = h as f32 / 720.0;
    match el {
        UiCustomElement::Label { anchor, offset, text, color, scale } => {
            let ts = if scale.is_finite() { (scale * s as f32).round().clamp(1.0, 16.0) as i32 } else { s };
            let tw = UiCanvas::measure_text(text, ts);
            let th = UiCanvas::line_height(ts);
            let (x, y) = anchored_box(*anchor, *offset, tw, th, w, h, s);
            c.draw_text_crisp(x, y, text, ts, [color[0], color[1], color[2], 250], true);
        }
        UiCustomElement::Bar { anchor, offset, width, label, fraction, color } => {
            let bw = layout_px(*width, unit).clamp(16 * s, w.max(16 * s));
            let bh = 12 * s;
            let (x, y) = anchored_box(*anchor, *offset, bw, bh, w, h, s);
            let frac = if fraction.is_finite() { fraction.clamp(0.0, 1.0) } else { 0.0 };
            let hi = lighten(*color, 48);
            draw_glass_bar(
                c,
                x,
                y,
                bw,
                bh,
                frac,
                [color[0], color[1], color[2], 235],
                [hi[0], hi[1], hi[2], 245],
                &truncate_text_px(label, bw - 12, sub_s),
                sub_s,
            );
        }
        UiCustomElement::Counter { anchor, offset, label, value, color } => {
            let inner = UiCanvas::measure_text(label, sub_s).max(UiCanvas::measure_text(value, s));
            let bw = (inner + 16 * s).min(w);
            let bh = UiCanvas::line_height(sub_s) + UiCanvas::line_height(s) + 14 * s;
            let (x, y) = anchored_box(*anchor, *offset, bw, bh, w, h, s);
            c.draw_glass_panel(x, y, bw, bh, 6.0 * s as f32, *color, 196);
            let lab = truncate_text_px(label, bw - 16 * s, sub_s);
            c.draw_text_crisp(x + 8 * s, y + 5 * s, &lab, sub_s, [196, 214, 234, 235], true);
            let hi = lighten(*color, 70);
            let val = truncate_text_px(value, bw - 16 * s, s);
            c.draw_text_crisp(
                x + 8 * s,
                y + 9 * s + UiCanvas::line_height(sub_s),
                &val,
                s,
                [hi[0], hi[1], hi[2], 255],
                true,
            );
        }
        UiCustomElement::Banner { text, subtitle, color } => {
            let big = s + 1;
            let inner = UiCanvas::measure_text(text, big).max(UiCanvas::measure_text(subtitle, sub_s));
            let bw = (inner + 40 * s).min(w - 20 * s).max(40 * s);
            let mut bh = UiCanvas::line_height(big) + 20 * s;
            if !subtitle.is_empty() {
                bh += UiCanvas::line_height(sub_s) + 6 * s;
            }
            let x = (w - bw) / 2;
            let y = h * 22 / 100 - bh / 2;
            c.draw_glass_panel(x, y, bw, bh, 8.0 * s as f32, *color, 220);
            let t = truncate_text_px(text, bw - 20 * s, big);
            c.draw_text_centered(w / 2, y + 10 * s, &t, big, [252, 254, 255, 255], true);
            if !subtitle.is_empty() {
                let st = truncate_text_px(subtitle, bw - 20 * s, sub_s);
                let hi = lighten(*color, 60);
                c.draw_text_centered(
                    w / 2,
                    y + 16 * s + UiCanvas::line_height(big),
                    &st,
                    sub_s,
                    [hi[0], hi[1], hi[2], 240],
                    true,
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Per-part timing probe for the HUD (run with `--ignored --nocapture`).
    #[test]
    #[ignore]
    fn hud_part_timing() {
        let n = 50;
        let time = |name: &str, f: &mut dyn FnMut(&mut UiCanvas)| {
            let mut c = UiCanvas::new(1280, 720);
            let t0 = std::time::Instant::now();
            for _ in 0..n {
                f(&mut c);
            }
            println!("{name}: {:.3} ms", t0.elapsed().as_secs_f64() * 1000.0 / n as f64);
        };
        let mm = UiMinimapSnapshot {
            cells: (0..25)
                .map(|i| UiMinimapCell {
                    dx: (i % 5) as f32 - 2.0,
                    dy: (i / 5) as f32 - 2.0,
                    is_exit: false,
                    is_open_sky: false,
                })
                .collect(),
            ..UiMinimapSnapshot::default()
        };
        time("glass panel 460x60", &mut |c| c.draw_glass_panel(20, 20, 460, 60, 12.0, [68, 198, 255], 178));
        time("glass panel 272x88", &mut |c| c.draw_glass_panel(20, 600, 272, 88, 12.0, [68, 198, 255], 188));
        time("compass", &mut |c| draw_compass_strip(c, 640, 20, 260, 32, 0.3, false, 2));
        time("minimap", &mut |c| draw_minimap_radar(c, 1120, 20, 140, &mm, 1));
        time("text 40 chars s2", &mut |c| {
            c.draw_text_crisp(30, 30, "Aether Euclidean Research Facility HUD.", 2, [244, 250, 255, 250], true)
        });
        time("text 40 chars s1", &mut |c| {
            c.draw_text_crisp(30, 30, "INTERACT [E] WITH 3D ARTIFACTS OR REACH.", 1, [244, 250, 255, 250], true)
        });
        time("reticle lines", &mut |c| {
            for i in 0..4 {
                c.draw_line_aa(630.0 + i as f32, 360.0, 640.0, 360.0, 2.4, [232, 246, 255, 210]);
            }
        });
        time("full hud", &mut |c| {
            draw_ingame_hud(c, &UiRenderContext { minimap: Some(mm.clone()), ..UiRenderContext::default() }, 2)
        });
    }

    /// Timing probe for the CPU overlay (run with `--ignored --nocapture`).
    #[test]
    #[ignore]
    fn render_rgba_timing() {
        let hud = UiRenderContext {
            minimap: Some(UiMinimapSnapshot {
                cells: (0..25)
                    .map(|i| UiMinimapCell {
                        dx: (i % 5) as f32 - 2.0,
                        dy: (i / 5) as f32 - 2.0,
                        is_exit: false,
                        is_open_sky: false,
                    })
                    .collect(),
                ..UiMinimapSnapshot::default()
            }),
            message: Some("CHECKPOINT SAVED".into()),
            active_music: Some("track_aether_ambient_synth".into()),
            ..UiRenderContext::default()
        };
        for (w, h) in [(1280u32, 720u32), (1920, 1080), (3840, 2160)] {
            for menu in [false, true] {
                let mut ui = UiController::new();
                if menu {
                    ui.open_pause();
                }
                let _ = ui.render_rgba(&hud, w, h);
                let n = 20;
                let t0 = std::time::Instant::now();
                for _ in 0..n {
                    std::hint::black_box(ui.render_rgba(&hud, w, h));
                }
                let ms = t0.elapsed().as_secs_f64() * 1000.0 / n as f64;
                let _ = ui.render_rgba_cached(&hud, w, h);
                let t1 = std::time::Instant::now();
                for _ in 0..n {
                    std::hint::black_box(ui.render_rgba_cached(&hud, w, h));
                }
                let hit = t1.elapsed().as_secs_f64() * 1000.0 / n as f64;
                println!("render_rgba {w}x{h} menu={menu}: {ms:.2} ms (cache hit {hit:.3} ms)");
            }
        }
    }

    #[test]
    fn ui_controller_navigates_settings_codex_dialogue_and_mouse_sliders() {
        let mut ui = UiController::new();
        let ctx = UiRenderContext {
            levels: vec![
                UiLevelItem {
                    id: "euclidean_facility".into(),
                    title: "Facility".into(),
                    mode_label: "Euclidean".into(),
                    is_current: true,
                },
                UiLevelItem {
                    id: "nexus_citadel_hub".into(),
                    title: "Nexus Citadel".into(),
                    mode_label: "Hybrid".into(),
                    is_current: false,
                },
            ],
            quests: vec![UiQuestSummary {
                id: "citadel_data_core".into(),
                title: "Recover Folded Archive Core".into(),
                objective: "Collect archive_data_core".into(),
                completed: false,
                reward_item: Some("citadel_passkey".into()),
            }],
            npcs: vec![UiNpcSummary {
                id: "npc_dr_vance".into(),
                name: "Dr. Elena Vance".into(),
                title: "Lead Physicist".into(),
                faction: "Aether Science".into(),
                role_label: "Quest Giver".into(),
                disposition_label: "Friendly".into(),
                disposition_color: [64, 232, 158],
                portrait_color: [56, 204, 248],
                behavior_label: "Idle".into(),
                distance_cells: Some(1.4),
                talked: true,
                has_quest: true,
            }],
            dialogue_tree: Some(UiDialogueView {
                npc_id: "npc_dr_vance".into(),
                speaker_name: "Dr. Elena Vance".into(),
                speaker_title: "Lead Physicist".into(),
                faction: "Aether Science".into(),
                role_label: "Quest Giver".into(),
                disposition_label: "Friendly".into(),
                disposition_color: [64, 232, 158],
                portrait_color: [56, 204, 248],
                body: "Can you retrieve the Quantum Data Core?".into(),
                choices: vec![
                    UiDialogueChoice {
                        label: "Accept Quest".into(),
                        locked: false,
                        requirement_hint: None,
                        tag_hint: None,
                    },
                    UiDialogueChoice {
                        label: "Deliver Core".into(),
                        locked: true,
                        requirement_hint: Some("archive_data_core".into()),
                        tag_hint: None,
                    },
                ],
                selected_choice: 0,
            }),
            minimap: Some(UiMinimapSnapshot {
                cells: vec![UiMinimapCell { dx: 0.0, dy: 0.0, is_exit: false, is_open_sky: true }],
                dots: vec![UiMinimapDot { dx: 1.0, dy: 0.5, color: [255, 212, 74], is_quest: true }],
                player_yaw: 0.4,
                mirrored: false,
            }),
            ..UiRenderContext::default()
        };

        // Test keyboard choice selection in dialogue
        let choice_cmd = ui.handle_dialogue_key(1, &ctx);
        assert_eq!(choice_cmd, Some(UiCommand::SelectDialogueChoice(1)));
        let rgba_diag = ui.render_rgba(&ctx, 1280, 720);
        assert_eq!(rgba_diag.len(), 1280 * 720 * 4);
        assert!(rgba_diag.iter().any(|&b| b > 0));

        // Test Codex screen toggle
        ui.handle_nav(UiNav::ToggleCodex, &ctx);
        assert_eq!(ui.screen, UiScreen::Codex);
        let rgba_codex = ui.render_rgba(&ctx, 1280, 720);
        assert!(rgba_codex.iter().any(|&b| b > 0));
        ui.handle_nav(UiNav::Right, &ctx);
        assert_eq!(ui.codex_tab, 1);
        let _ = ui.render_rgba(&ctx, 1280, 720);

        // Open Pause -> Settings (row 3) and adjust Music bus (row 1)
        ui.open_pause();
        assert_eq!(ui.screen, UiScreen::PauseMenu);
        let _ = ui.render_rgba(&ctx, 1280, 720);
        for _ in 0..3 {
            ui.handle_nav(UiNav::Down, &ctx);
        }
        ui.handle_nav(UiNav::Confirm, &ctx);
        assert_eq!(ui.screen, UiScreen::Settings);

        ui.handle_nav(UiNav::Down, &ctx);
        let cmd = ui.handle_nav(UiNav::Right, &ctx);
        assert!(matches!(cmd, Some(UiCommand::SetBusVolume { bus: AudioBus::Music, .. })));
        let _ = ui.render_rgba(&ctx, 1280, 720);
    }

    #[test]
    fn clicking_a_volume_row_label_selects_it_without_changing_the_volume() {
        let (w, h) = (1280u32, 720u32);
        let s = ui_scale(h);
        let ctx = UiRenderContext::default();
        let mut ui = UiController::new();
        ui.screen = UiScreen::Settings;
        let lay = settings_layout(w as i32, h as i32, s);
        let row = lay.row_rects[1];
        let ty = (row.y + row.h / 2) as f32;

        // On the label text, left of the track: select only.
        let cmd = ui.handle_pointer_down((row.x + 10) as f32, ty, w, h, &ctx);
        assert_eq!(cmd, None);
        assert_eq!(ui.selected, 1);
        assert_eq!(ui.handle_pointer_move((row.x + 400) as f32, ty, w, h, &ctx), None, "no drag started");
        ui.handle_pointer_up();

        // On the percentage text right of the track: select only.
        let track = lay.slider_tracks[1];
        let right = (track.x + track.w + 40) as f32;
        assert_eq!(ui.handle_pointer_down(right, ty, w, h, &ctx), None);

        // On the middle of the track: sets the volume and starts a drag.
        let mid = (track.x + track.w / 2) as f32;
        match ui.handle_pointer_down(mid, ty, w, h, &ctx) {
            Some(UiCommand::SetBusVolume { bus: AudioBus::Music, volume }) => {
                assert!((volume - 0.75).abs() < 0.03, "{volume}")
            }
            other => panic!("expected a Music volume change, got {other:?}"),
        }
        assert!(ui.handle_pointer_move(mid + 10.0, ty, w, h, &ctx).is_some(), "drag continues");
    }

    fn levels(n: usize) -> Vec<UiLevelItem> {
        (0..n)
            .map(|i| UiLevelItem {
                id: format!("level_{i}"),
                title: format!("Level {i}"),
                mode_label: "Euclidean".into(),
                is_current: i == 0,
            })
            .collect()
    }

    #[test]
    fn long_level_lists_scroll_inside_the_panel() {
        let (w, h) = (1280i32, 720i32);
        let s = ui_scale(h as u32);
        let ctx = UiRenderContext { levels: levels(15), ..UiRenderContext::default() };
        let mut ui = UiController::new();
        ui.open_pause();
        ui.selected = 2;
        ui.handle_nav(UiNav::Confirm, &ctx);
        assert_eq!(ui.screen, UiScreen::LevelSelect);
        let back = level_back_rect(w, h, s, 15);
        for _ in 0..14 {
            ui.handle_nav(UiNav::Down, &ctx);
        }
        assert_eq!(ui.selected, 14);
        let rects = level_row_rects(w, h, s, 15, ui.level_scroll);
        assert_eq!(rects.len(), LEVEL_ROWS_VISIBLE);
        assert_eq!(rects.last().unwrap().0, 14, "the selected last level is visible");
        for (_, r) in &rects {
            assert!(r.y + r.h <= back.y, "row {r:?} overlaps the footer at {}", back.y);
            assert!(r.y >= 0 && r.y + r.h <= h);
        }
        // Clicking the first visible row picks the level it shows, not level 0.
        let (first_idx, first) = rects[0];
        assert_eq!(first_idx, 5);
        let cmd = ui.handle_pointer_down((first.x + 20) as f32, (first.y + 4) as f32, w as u32, h as u32, &ctx);
        assert_eq!(cmd, Some(UiCommand::LoadLevel("level_5".into())));
        // Wrapping back up to the top scrolls back.
        let mut ui = UiController::new();
        ui.screen = UiScreen::LevelSelect;
        ui.selected = 14;
        ui.handle_nav(UiNav::Down, &ctx);
        assert_eq!((ui.selected, ui.level_scroll), (0, 0));
    }

    #[test]
    fn pause_menu_shows_the_real_level_count() {
        assert_eq!(level_manager_label(0), "Level Manager");
        assert_eq!(level_manager_label(1), "Level Manager (1 World)");
        assert_eq!(level_manager_label(3), "Level Manager (3 Worlds)");
    }

    /// Count of pixels that differ between two overlays inside `(x0, y0)..(x1, y1)`.
    fn changed(a: &[u8], b: &[u8], w: u32, x0: i32, y0: i32, x1: i32, y1: i32) -> usize {
        let mut n = 0;
        for y in y0.max(0)..y1 {
            for x in x0.max(0)..x1 {
                let i = ((y as u32 * w + x as u32) * 4) as usize;
                if i + 4 <= a.len() && a[i..i + 4] != b[i..i + 4] {
                    n += 1;
                }
            }
        }
        n
    }

    #[test]
    fn custom_hud_elements_draw_at_their_anchors() {
        let (w, h) = (1280u32, 720u32);
        let s = ui_scale(h);
        let ui = UiController::new();
        let base_ctx = UiRenderContext { crosshair: false, ..UiRenderContext::default() };
        let base = ui.render_rgba(&base_ctx, w, h);
        let anchors = [
            UiAnchor::TopLeft,
            UiAnchor::TopCenter,
            UiAnchor::TopRight,
            UiAnchor::CenterLeft,
            UiAnchor::Center,
            UiAnchor::CenterRight,
            UiAnchor::BottomLeft,
            UiAnchor::BottomCenter,
            UiAnchor::BottomRight,
        ];
        for anchor in anchors {
            // Offset away from the built-in HUD so only the element can change these pixels.
            let offset = match anchor {
                UiAnchor::TopLeft | UiAnchor::TopCenter | UiAnchor::TopRight => [0.0, 120.0],
                UiAnchor::BottomLeft | UiAnchor::BottomCenter | UiAnchor::BottomRight => [0.0, -140.0],
                _ => [0.0, 40.0],
            };
            let el = UiCustomElement::Label { anchor, offset, text: "WAVE 3".into(), color: [255, 90, 40], scale: 1.0 };
            let ctx = UiRenderContext { custom: vec![el], ..base_ctx.clone() };
            let img = ui.render_rgba(&ctx, w, h);
            let tw = UiCanvas::measure_text("WAVE 3", s);
            let th = UiCanvas::line_height(s);
            let (x, y) = anchored_box(anchor, offset, tw, th, w as i32, h as i32, s);
            let inside = changed(&base, &img, w, x, y, x + tw, y + th);
            assert!(inside > 20, "{anchor:?}: only {inside} pixels changed at ({x}, {y})");
            let total = changed(&base, &img, w, 0, 0, w as i32, h as i32);
            let near = changed(&base, &img, w, x - 4, y - 4, x + tw + 4, y + th + 4);
            assert_eq!(total, near, "{anchor:?}: pixels changed outside the label");
        }

        // A bar, a counter and a banner each change pixels where they are placed.
        let bar = UiCustomElement::Bar {
            anchor: UiAnchor::TopCenter,
            offset: [0.0, 80.0],
            width: 300.0,
            label: "BOSS".into(),
            fraction: 0.6,
            color: [220, 40, 60],
        };
        let counter = UiCustomElement::Counter {
            anchor: UiAnchor::CenterLeft,
            offset: [0.0, 0.0],
            label: "SCORE".into(),
            value: "12500".into(),
            color: [60, 200, 255],
        };
        let banner = UiCustomElement::Banner {
            text: "WAVE CLEARED".into(),
            subtitle: "Next wave in 5".into(),
            color: [80, 230, 150],
        };
        for (el, (cx, cy)) in [
            (bar, (w as i32 / 2, 10 * s + 80 * h as i32 / 720 + 6 * s)),
            (counter, (10 * s + 6 * s, h as i32 / 2)),
            (banner, (w as i32 / 2, h as i32 * 22 / 100)),
        ] {
            let ctx = UiRenderContext { custom: vec![el.clone()], ..base_ctx.clone() };
            let img = ui.render_rgba(&ctx, w, h);
            let n = changed(&base, &img, w, cx - 8, cy - 4, cx + 8, cy + 4);
            assert!(n > 10, "{el:?}: {n} pixels changed near ({cx}, {cy})");
        }
    }

    #[test]
    fn custom_hud_elements_are_clipped_and_drawn_under_menus() {
        let ui_hud = UiController::new();
        let wild = vec![
            UiCustomElement::Bar {
                anchor: UiAnchor::BottomRight,
                offset: [f32::MAX, f32::NAN],
                width: 1.0e12,
                label: "X".repeat(5000),
                fraction: f32::NAN,
                color: [1, 2, 3],
            },
            UiCustomElement::Label {
                anchor: UiAnchor::TopLeft,
                offset: [-5000.0, -5000.0],
                text: "off screen".into(),
                color: [255, 255, 255],
                scale: 1.0e9,
            },
            UiCustomElement::Counter {
                anchor: UiAnchor::Center,
                offset: [900.0, 0.0],
                label: "half off the right edge".into(),
                value: "999999999".into(),
                color: [255, 255, 0],
            },
        ];
        let ctx = UiRenderContext { custom: wild, ..UiRenderContext::default() };
        for (w, h) in [(160u32, 120u32), (1280, 720), (333, 1999)] {
            let img = ui_hud.render_rgba(&ctx, w, h);
            assert_eq!(img.len(), (w * h * 4) as usize);
        }

        // Under the pause menu the banner is still drawn, darkened by the menu veil.
        let banner = UiRenderContext {
            custom: vec![UiCustomElement::Banner {
                text: "BOSS INCOMING".into(),
                subtitle: String::new(),
                color: [255, 60, 60],
            }],
            ..UiRenderContext::default()
        };
        let mut paused = UiController::new();
        paused.open_pause();
        let with = paused.render_rgba(&banner, 1280, 720);
        let without = paused.render_rgba(&UiRenderContext::default(), 1280, 720);
        let y = 720 * 22 / 100;
        assert!(changed(&with, &without, 1280, 0, y - 2, 1280, y + 2) > 0);
    }

    #[test]
    fn cached_overlay_redraws_only_when_something_changes() {
        let mut ui = UiController::new();
        let ctx = UiRenderContext::default();
        let fresh = ui.render_rgba(&ctx, 640, 360);
        assert_eq!(ui.render_rgba_cached(&ctx, 640, 360), fresh.as_slice());
        assert_eq!(ui.render_rgba_cached(&ctx, 640, 360), fresh.as_slice());
        assert_eq!(ui.overlay_redraw_count(), 1);
        let ctx2 = UiRenderContext { health: 40.0, ..UiRenderContext::default() };
        let fresh2 = ui.render_rgba(&ctx2, 640, 360);
        assert_eq!(ui.render_rgba_cached(&ctx2, 640, 360), fresh2.as_slice());
        // Only the vitals card changed: a partial redraw.
        assert_eq!(ui.overlay_redraw_count(), 1);
        assert_eq!(ui.overlay_partial_redraw_count(), 1);
        ui.open_pause();
        let _ = ui.render_rgba_cached(&ctx2, 640, 360);
        let _ = ui.render_rgba_cached(&ctx2, 800, 450);
        assert_eq!(ui.overlay_redraw_count(), 3);
    }
}

#[cfg(test)]
mod codex_scroll_tests {
    use super::*;

    fn quests(n: usize) -> Vec<UiQuestSummary> {
        (0..n)
            .map(|i| UiQuestSummary {
                id: format!("q{i}"),
                title: format!("Quest {i}"),
                objective: format!("Do thing {i}"),
                completed: i % 3 == 0,
                reward_item: None,
            })
            .collect()
    }

    fn npcs(n: usize) -> Vec<UiNpcSummary> {
        (0..n)
            .map(|i| UiNpcSummary {
                id: format!("npc{i}"),
                name: format!("NPC {i}"),
                title: String::new(),
                faction: "Test".into(),
                role_label: "Villager".into(),
                disposition_label: "Friendly".into(),
                disposition_color: [60, 220, 150],
                portrait_color: [60, 160, 240],
                behavior_label: "Idle".into(),
                distance_cells: Some(i as f32),
                talked: false,
                has_quest: false,
            })
            .collect()
    }

    #[test]
    fn quest_journal_scrolls_to_reach_every_quest() {
        let (w, h) = (1280i32, 720i32);
        let s = ui_scale(h as u32);
        let ctx = UiRenderContext { quests: quests(9), ..UiRenderContext::default() };
        let mut ui = UiController::new();
        ui.handle_nav(UiNav::ToggleCodex, &ctx);
        assert_eq!((ui.screen, ui.codex_tab), (UiScreen::Codex, 0));
        for _ in 0..8 {
            ui.handle_nav(UiNav::Down, &ctx);
        }
        assert_eq!(ui.selected, 8, "the last quest can be selected");
        let rects = codex_item_rects(w, h, s, 0, 9, ui.codex_scroll);
        assert_eq!(rects.len(), 4);
        assert_eq!(rects.last().unwrap().0, 8, "and is on screen");
        // Every visible card sits above the inventory strip.
        let mh = (224 * s).min(h - 24 * s);
        let inv_y = (h - mh) / 2 + mh - 42 * s;
        for (_, r) in &rects {
            assert!(r.y + r.h <= inv_y, "{r:?} overlaps the inventory strip at {inv_y}");
        }
        // The wheel scrolls back up one item per line, and the drawing changes with it.
        let at_bottom = ui.render_rgba(&ctx, w as u32, h as u32);
        ui.handle_scroll(8.0, &ctx);
        assert_eq!((ui.selected, ui.codex_scroll), (0, 0));
        assert_ne!(ui.render_rgba(&ctx, w as u32, h as u32), at_bottom);
        // Hovering a card selects it.
        ui.handle_scroll(-5.0, &ctx);
        let rects = codex_item_rects(w, h, s, 0, 9, ui.codex_scroll);
        let (idx, r) = rects[0];
        ui.handle_pointer_move((r.x + 30) as f32, (r.y + 5) as f32, w as u32, h as u32, &ctx);
        assert_eq!(ui.selected, idx);
    }

    #[test]
    fn npc_directory_scrolls_by_rows_of_two() {
        let ctx = UiRenderContext { npcs: npcs(11), ..UiRenderContext::default() };
        let mut ui = UiController::new();
        ui.open_codex();
        ui.handle_nav(UiNav::Right, &ctx);
        assert_eq!(ui.codex_tab, 1);
        for _ in 0..10 {
            ui.handle_nav(UiNav::Down, &ctx);
        }
        assert_eq!(ui.selected, 10);
        // Rows of two: items 6..=10 are the last three rows (the third has one card).
        assert_eq!(ui.codex_scroll, 6);
        let rects = codex_item_rects(1280, 720, 2, 1, 11, ui.codex_scroll);
        assert_eq!(rects.iter().map(|(i, _)| *i).collect::<Vec<_>>(), [6, 7, 8, 9, 10]);
        // Left switches tab and resets the list.
        ui.handle_nav(UiNav::Left, &ctx);
        assert_eq!((ui.codex_tab, ui.selected, ui.codex_scroll), (0, 0, 0));
        // Short lists never scroll.
        let short = UiRenderContext { npcs: npcs(3), ..UiRenderContext::default() };
        ui.handle_nav(UiNav::Right, &short);
        ui.handle_nav(UiNav::Down, &short);
        ui.handle_nav(UiNav::Down, &short);
        assert_eq!((ui.selected, ui.codex_scroll), (2, 0));
    }
}

#[cfg(test)]
mod weapon_dock_tests {
    use super::*;

    /// Pixels that differ between `a` and `b` in the bottom-right quarter of a `w x h` image.
    fn dock_diff(a: &[u8], b: &[u8], w: usize, h: usize) -> usize {
        (h / 2..h)
            .flat_map(|y| (w / 2..w).map(move |x| (y * w + x) * 4))
            .filter(|&i| a[i..i + 4] != b[i..i + 4])
            .count()
    }

    #[test]
    fn the_weapon_dock_shows_the_equipped_weapon_its_reserve_and_reloads() {
        let plasma = UiRenderContext::default();
        assert_eq!(weapon_dock_text(&plasma), ("PLASMA 24/24".to_string(), None));
        let smg = UiRenderContext {
            weapon_label: "SMG".into(),
            ammo: 7,
            max_ammo: 30,
            reserve_ammo: Some(120),
            ..UiRenderContext::default()
        };
        assert_eq!(weapon_dock_text(&smg), ("SMG 07/30".to_string(), Some("+120".to_string())));
        let endless = UiRenderContext { reserve_ammo: Some(0), reserve_infinite: true, ..smg.clone() };
        assert_eq!(weapon_dock_text(&endless).1.as_deref(), Some("+INF"));
        let reloading = UiRenderContext { reload_progress: Some(0.5), ..smg.clone() };
        assert_eq!(weapon_dock_text(&reloading).1.as_deref(), Some("RELOAD"));

        let ui = UiController::new();
        let (w, h) = (1280usize, 720usize);
        let draw = |ctx: &UiRenderContext| ui.render_rgba(ctx, w as u32, h as u32);
        let base = draw(&plasma);
        let renamed = draw(&UiRenderContext { weapon_label: "RAILGUN".into(), ..UiRenderContext::default() });
        assert!(dock_diff(&base, &renamed, w, h) > 20, "the label is drawn from the context");
        assert!(dock_diff(&draw(&smg), &draw(&reloading), w, h) > 20, "reloading changes the dock");
    }

    #[test]
    fn a_minimal_hud_drops_the_combat_panels_and_keeps_the_title_toasts_and_game_elements() {
        let ui = UiController::new();
        let (w, h) = (1280usize, 720usize);
        let full = UiRenderContext {
            message: Some("A TOAST".into()),
            custom: vec![UiCustomElement::Counter {
                anchor: UiAnchor::CenterRight,
                offset: [0.0, 0.0],
                label: "CATS".into(),
                value: "3 / 7".into(),
                color: [236, 196, 128],
            }],
            ..UiRenderContext::default()
        };
        let minimal = UiRenderContext { panels: HudPanels::MINIMAL, ..full.clone() };
        let a = ui.render_rgba(&full, w as u32, h as u32);
        let b = ui.render_rgba(&minimal, w as u32, h as u32);
        let drawn = |img: &[u8], x0: usize, x1: usize, y0: usize, y1: usize| {
            (y0..y1).flat_map(|y| (x0..x1).map(move |x| (y * w + x) * 4 + 3)).filter(|&i| img[i] > 0).count()
        };
        // vitals card (bottom left) and weapon dock (bottom right) are gone
        assert!(drawn(&a, 0, 320, h - 120, h) > 1000 && drawn(&b, 0, 320, h - 120, h) == 0);
        assert!(drawn(&a, w - 320, w, h - 120, h) > 1000 && drawn(&b, w - 320, w, h - 120, h) == 0);
        // and so is the compass strip at the top centre
        assert!(drawn(&a, w / 2 - 60, w / 2 + 60, 0, 30) > 0 && drawn(&b, w / 2 - 60, w / 2 + 60, 0, 30) == 0);
        // the title card, the toast and the game's own counter are unchanged
        assert_eq!(region_diff(&a, &b, w, 0, 500, 0, 100), 0, "title card");
        assert!(drawn(&b, w / 2 - 150, w / 2 + 150, 30, 160) > 0, "toast");
        assert_eq!(
            region_diff(&a, &b, w, w as i32 - 360, w as i32, h as i32 / 2 - 60, h as i32 / 2 + 60),
            0,
            "custom counter"
        );
    }

    /// Pixels that differ between `a` and `b` (both `w` wide) inside `x0..x1`, `y0..y1`.
    fn region_diff(a: &[u8], b: &[u8], w: usize, x0: i32, x1: i32, y0: i32, y1: i32) -> usize {
        (y0..y1)
            .flat_map(|y| (x0..x1).map(move |x| (y as usize * w + x as usize) * 4))
            .filter(|&i| a[i..i + 4] != b[i..i + 4])
            .count()
    }

    #[test]
    fn a_long_weapon_name_is_cut_short_before_the_reserve_and_the_dock_edge() {
        let ui = UiController::new();
        let (w, h) = (1280usize, 720usize);
        let s = ui_scale(h as u32);
        let (dock_w, pad) = (142 * s, 10 * s);
        let dock_x = w as i32 - pad - dock_w;
        let dock_y = h as i32 - pad - 36 * s;
        // The label line, shadow included.
        let (y0, y1) = (dock_y + 4 * s, dock_y + 16 * s);
        let draw = |label: &str, reserve: Option<u32>| {
            ui.render_rgba(
                &UiRenderContext { weapon_label: label.into(), reserve_ammo: reserve, ..UiRenderContext::default() },
                w as u32,
                h as u32,
            )
        };
        let long_name = "W".repeat(80);

        // With a reserve: the name stops before "+120", which is drawn exactly as beside a
        // short name.
        let side_x = dock_x + dock_w - 8 * s - UiCanvas::measure_text("+120", s);
        let (long, short) = (draw(&long_name, Some(120)), draw("X", Some(120)));
        assert_eq!(
            region_diff(&long, &short, w, side_x - 2 * s, w as i32, y0, y1),
            0,
            "the long name must not run into the reserve or past the dock"
        );
        assert!(
            region_diff(&long, &short, w, dock_x + 8 * s, side_x - 4 * s, y0, y1) > 50,
            "the long name is drawn up to the reserve"
        );

        // Without a reserve: it stops before the dock's right edge.
        let (long, short) = (draw(&long_name, None), draw("X", None));
        assert_eq!(
            region_diff(&long, &short, w, dock_x + dock_w - 6 * s, w as i32, y0, y1),
            0,
            "the long name must stay inside the dock"
        );
    }

    #[test]
    fn hidden_panels_and_non_camcorder_elapsed_secs_skip_partial_work() {
        let base = UiRenderContext {
            profile: PostProfile::CleanModern,
            panels: HudPanels::MINIMAL,
            ..UiRenderContext::default()
        };
        let mut next = base.clone();
        next.elapsed_secs += 1.0;
        next.player_yaw += 0.5;
        next.health -= 10.0;
        next.ammo = next.ammo.saturating_sub(1);
        next.fps = 123.0;
        assert!(matches!(overlay_change(&base, &next, true), OverlayChange::None));

        // Even when a visible-flag region draws nothing at narrow width (`w < 560` hides compass),
        // `redraw_partial` advances `cache.ctx` so subsequent idle frames hit `OverlayChange::None`.
        let mut ui = UiController::new();
        let narrow = UiRenderContext::default();
        let _ = ui.render_rgba_cached(&narrow, 480, 270);
        let rev = ui.overlay_revision();
        let mut turned = narrow.clone();
        turned.player_yaw = 1.25;
        let _ = ui.render_rgba_cached(&turned, 480, 270);
        assert_eq!(ui.overlay_revision(), rev);
        let cached_ctx = &ui.overlay_cache.as_ref().unwrap().ctx;
        assert!(matches!(overlay_change(cached_ctx, &turned, true), OverlayChange::None));
    }
}
