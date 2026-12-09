//! # Manifold UI (`manifold-ui`)
//!
//! Zero-bloat, pure-Rust interactive UI, Menu, Settings, Inventory HUD, and Dialogue compositor
//! rendered directly into Manifold Engine's GPU RGBA8 HUD overlay pass:
//! - [`UiScreen::InGame`]: Crosshair, Health/Stamina/Battery bars, Plasma Ammo counter, collected
//!   Keycards/Relics inventory strip, active Level & Audio Center soundtrack badge, objective line,
//!   toast banners, and multi-line NPC/Terminal Dialogue Overlay.
//! - [`UiScreen::PauseMenu`]: Resume, Save/Restore Checkpoint, Level Select, Audio/RT Settings, Quit.
//! - [`UiScreen::LevelSelect`]: Interactive browser over all levels registered in `LevelManager`.
//! - [`UiScreen::Settings`]: Live Audio Center submix sliders (`Master`, `Music`, `Ambience`, `SFX`, `UI`)
//!   and Renderer toggles (`RayQuality`, `Upscaler`, `QualityPreset`, `DebugView`).

#![forbid(unsafe_code)]

use manifold_assets::{AtlasImage, draw_text};
use manifold_audio::AudioBus;
use manifold_core::view::PostProfile;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum UiScreen {
    #[default]
    InGame,
    PauseMenu,
    LevelSelect,
    Settings,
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
}

/// High-level action emitted by [`UiController`] when the user confirms or adjusts a menu item.
#[derive(Clone, Debug, PartialEq)]
pub enum UiCommand {
    Resume,
    SaveCheckpoint,
    RestoreCheckpoint,
    LoadLevel(String),
    SetBusVolume { bus: AudioBus, volume: f32 },
    CycleRayQuality,
    CycleUpscaler,
    CyclePreset,
    CycleDebugView,
    DismissDialogue,
    Quit,
}

/// Summary row passed from `LevelManager` into the Level Select menu.
#[derive(Clone, Debug, PartialEq)]
pub struct UiLevelItem {
    pub id: String,
    pub title: String,
    pub mode_label: String,
    pub is_current: bool,
}

/// Snapshot of Audio Center & Renderer settings rendered in [`UiScreen::Settings`].
#[derive(Clone, Debug, PartialEq)]
pub struct UiSettingsSnapshot {
    pub bus_volumes: [f32; 5],
    pub ray_quality_label: String,
    pub upscaler_label: String,
    pub preset_label: String,
    pub debug_view_label: String,
}

impl Default for UiSettingsSnapshot {
    fn default() -> Self {
        Self {
            bus_volumes: [0.82, 0.62, 0.55, 0.88, 0.85],
            ray_quality_label: "High".into(),
            upscaler_label: "Auto (TSR+RCAS)".into(),
            preset_label: "Quality".into(),
            debug_view_label: "None".into(),
        }
    }
}

/// Complete gameplay telemetry rendered by [`UiController::render_rgba`].
#[derive(Clone, Debug)]
pub struct UiRenderContext {
    pub profile: PostProfile,
    pub title: String,
    pub objective: String,
    pub status_line: String,
    pub message: Option<String>,
    pub dialogue: Option<(String, String)>,
    pub health: f32,
    pub max_health: f32,
    pub stamina: f32,
    pub battery: f32,
    pub ammo: u32,
    pub max_ammo: u32,
    pub grounded: bool,
    pub items: Vec<String>,
    pub active_music: Option<String>,
    pub elapsed_secs: f32,
    pub crosshair: bool,
    pub levels: Vec<UiLevelItem>,
    pub settings: UiSettingsSnapshot,
}

impl Default for UiRenderContext {
    fn default() -> Self {
        Self {
            profile: PostProfile::CleanModern,
            title: "MANIFOLD ENGINE".into(),
            objective: String::new(),
            status_line: String::new(),
            message: None,
            dialogue: None,
            health: 100.0,
            max_health: 100.0,
            stamina: 1.0,
            battery: 1.0,
            ammo: 24,
            max_ammo: 24,
            grounded: true,
            items: Vec::new(),
            active_music: None,
            elapsed_secs: 0.0,
            crosshair: true,
            levels: Vec::new(),
            settings: UiSettingsSnapshot::default(),
        }
    }
}

/// Interactive keyboard/gamepad/mouse UI state machine and RGBA8 overlay painter.
#[derive(Clone, Debug, Default)]
pub struct UiController {
    pub screen: UiScreen,
    pub selected: usize,
}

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
    }

    pub fn close_menu(&mut self) {
        self.screen = UiScreen::InGame;
        self.selected = 0;
    }

    /// Process a UI navigation input and return an optional [`UiCommand`] to execute.
    pub fn handle_nav(&mut self, nav: UiNav, ctx: &UiRenderContext) -> Option<UiCommand> {
        if nav == UiNav::TogglePause {
            if self.screen == UiScreen::InGame {
                self.open_pause();
                return None;
            } else {
                self.close_menu();
                return Some(UiCommand::Resume);
            }
        }

        if self.screen == UiScreen::InGame {
            if ctx.dialogue.is_some() && matches!(nav, UiNav::Confirm | UiNav::Back) {
                return Some(UiCommand::DismissDialogue);
            }
            return None;
        }

        let count = self.item_count(ctx).max(1);
        match nav {
            UiNav::Up => {
                self.selected = if self.selected == 0 {
                    count - 1
                } else {
                    self.selected - 1
                };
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
                UiScreen::LevelSelect | UiScreen::Settings => {
                    self.screen = UiScreen::PauseMenu;
                    self.selected = 0;
                    None
                }
                UiScreen::InGame => None,
            },
            UiNav::Left | UiNav::Right => {
                if self.screen == UiScreen::Settings {
                    let delta = if nav == UiNav::Right { 0.10 } else { -0.10 };
                    return self.adjust_setting(self.selected, delta, &ctx.settings);
                }
                None
            }
            UiNav::Confirm => match self.screen {
                UiScreen::PauseMenu => match self.selected {
                    0 => {
                        self.close_menu();
                        Some(UiCommand::Resume)
                    }
                    1 => {
                        self.close_menu();
                        Some(UiCommand::SaveCheckpoint)
                    }
                    2 => {
                        self.close_menu();
                        Some(UiCommand::RestoreCheckpoint)
                    }
                    3 => {
                        self.screen = UiScreen::LevelSelect;
                        self.selected = ctx
                            .levels
                            .iter()
                            .position(|l| l.is_current)
                            .unwrap_or(0);
                        None
                    }
                    4 => {
                        self.screen = UiScreen::Settings;
                        self.selected = 0;
                        None
                    }
                    _ => Some(UiCommand::Quit),
                },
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
                    if self.selected == 9 {
                        self.screen = UiScreen::PauseMenu;
                        self.selected = 0;
                        None
                    } else {
                        self.adjust_setting(self.selected, 0.10, &ctx.settings)
                    }
                }
                UiScreen::InGame => None,
            },
            UiNav::TogglePause => None,
        }
    }

    fn item_count(&self, ctx: &UiRenderContext) -> usize {
        match self.screen {
            UiScreen::InGame => 0,
            UiScreen::PauseMenu => 6,
            UiScreen::LevelSelect => ctx.levels.len().max(1),
            UiScreen::Settings => 10,
        }
    }

    fn adjust_setting(
        &self,
        row: usize,
        delta: f32,
        s: &UiSettingsSnapshot,
    ) -> Option<UiCommand> {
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
            _ => None,
        }
    }

    /// Paint the complete RGBA8 HUD / Menu / Dialogue overlay (`w * h * 4` bytes) for GPU compositing.
    pub fn render_rgba(&self, ctx: &UiRenderContext, w: u32, h: u32) -> Vec<u8> {
        let mut img = AtlasImage::new(w, h);
        if w < 128 || h < 96 {
            return img.rgba;
        }
        let scale = ((h / 360).max(1)).min(3) as i32;
        let pad = 14 * scale;

        // 1. Always paint the active In-Game HUD layer underneath menus
        draw_ingame_hud(&mut img, ctx, scale, pad);

        // 2. Dialogue overlay box (when active in-game)
        if self.screen == UiScreen::InGame
            && let Some((speaker, body)) = &ctx.dialogue
        {
            draw_dialogue_box(&mut img, speaker, body, scale);
        }

        // 3. Interactive Pause / Level Select / Settings modal window
        if self.screen != UiScreen::InGame {
            // Subtle dimmed backdrop
            img.fill_rect(0, 0, w as i32, h as i32, [6, 10, 16, 165]);
            match self.screen {
                UiScreen::PauseMenu => draw_pause_menu(&mut img, self.selected, scale),
                UiScreen::LevelSelect => draw_level_select(&mut img, &ctx.levels, self.selected, scale),
                UiScreen::Settings => draw_settings_menu(&mut img, &ctx.settings, self.selected, scale),
                UiScreen::InGame => {}
            }
        }

        img.rgba
    }
}

fn draw_panel(img: &mut AtlasImage, x: i32, y: i32, w: i32, h: i32, bg: [u8; 4], border: [u8; 4]) {
    img.fill_rect(x, y, w, h, bg);
    img.fill_rect(x, y, w, 2, border);
    img.fill_rect(x, y + h - 2, w, 2, border);
    img.fill_rect(x, y, 2, h, border);
    img.fill_rect(x + w - 2, y, 2, h, border);
}

fn draw_bar(
    img: &mut AtlasImage,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    frac: f32,
    fill: [u8; 4],
    label: &str,
    scale: i32,
) {
    draw_panel(img, x, y, w, h, [14, 18, 26, 200], [65, 85, 112, 220]);
    let fw = ((w - 4) as f32 * frac.clamp(0.0, 1.0)) as i32;
    if fw > 0 {
        img.fill_rect(x + 2, y + 2, fw, h - 4, fill);
    }
    draw_text(img, x + 5 * scale, y + (h - 7 * scale) / 2, label, scale, [242, 248, 255, 245]);
}

fn draw_ingame_hud(img: &mut AtlasImage, ctx: &UiRenderContext, scale: i32, pad: i32) {
    let w = img.width as i32;
    let h = img.height as i32;

    if ctx.profile == PostProfile::RetroCamcorder {
        img.fill_rect(pad, pad, 8 * scale, 8 * scale, [235, 42, 36, 235]);
        draw_text(img, pad + 12 * scale, pad + scale, "REC", scale, [248, 248, 242, 235]);
        let mins = (ctx.elapsed_secs as u32) / 60;
        let secs = (ctx.elapsed_secs as u32) % 60;
        let frames = ((ctx.elapsed_secs.fract()) * 30.0) as u32;
        let tc = format!("TC 00:{mins:02}:{secs:02}:{frames:02}");
        draw_text(img, pad, h - pad - 8 * scale, &tc, scale, [240, 240, 232, 230]);
    } else {
        if ctx.crosshair {
            let cx = w / 2;
            let cy = h / 2;
            let col = [225, 246, 255, 210];
            img.fill_rect(cx - 6 * scale, cy, 4 * scale, scale, col);
            img.fill_rect(cx + 3 * scale, cy, 4 * scale, scale, col);
            img.fill_rect(cx, cy - 6 * scale, scale, 4 * scale, col);
            img.fill_rect(cx, cy + 3 * scale, scale, 4 * scale, col);
        }
        if !ctx.title.is_empty() {
            draw_text(img, pad, pad, &ctx.title.to_ascii_uppercase(), scale, [230, 242, 255, 235]);
        }
        if !ctx.objective.is_empty() {
            draw_text(
                img,
                pad,
                pad + 11 * scale,
                &ctx.objective.to_ascii_uppercase(),
                scale,
                [120, 215, 252, 225],
            );
        }
        // Top-right Audio Center soundtrack & inventory chip badge
        if let Some(tr) = &ctx.active_music {
            let badge = format!("BGM {}", tr.to_ascii_uppercase());
            let bw = (badge.len() as i32) * 6 * scale;
            draw_text(img, (w - pad - bw).max(pad), pad, &badge, scale, [160, 200, 225, 185]);
        }
        if !ctx.items.is_empty() {
            let inv = format!("ITEMS: {}", ctx.items.join(", ").to_ascii_uppercase());
            let iw = (inv.len() as i32) * 6 * scale;
            draw_text(
                img,
                (w - pad - iw).max(pad),
                pad + 11 * scale,
                &inv,
                scale,
                [245, 210, 95, 235],
            );
        }
    }

    // Bottom-left Health + Stamina/Battery + Plasma Ammo bars
    let bar_w = 108 * scale;
    let bar_h = 11 * scale;
    let base_y = h - pad - bar_h * 2 - 6 * scale;
    let hp_frac = ctx.health / ctx.max_health.max(1.0);
    let hp_col = if hp_frac > 0.35 {
        [52, 198, 120, 230]
    } else {
        [232, 62, 52, 235]
    };
    draw_bar(
        img,
        pad,
        base_y,
        bar_w,
        bar_h,
        hp_frac,
        hp_col,
        &format!("HP {:3.0}", ctx.health.max(0.0)),
        scale,
    );
    draw_bar(
        img,
        pad,
        base_y + bar_h + 4 * scale,
        bar_w,
        bar_h,
        ctx.stamina,
        [55, 175, 235, 225],
        &format!("STM {:3.0}%", ctx.stamina * 100.0),
        scale,
    );

    // Bottom-right Plasma Ammo & Jump status panel
    let ammo_str = format!("PLASMA {:02}/{:02}", ctx.ammo, ctx.max_ammo);
    let aw = (ammo_str.len() as i32) * 6 * scale + 12 * scale;
    let ax = (w - pad - aw).max(pad);
    draw_panel(img, ax, base_y + bar_h + 2 * scale, aw, bar_h + 4 * scale, [14, 20, 30, 200], [72, 168, 225, 220]);
    draw_text(img, ax + 6 * scale, base_y + bar_h + 5 * scale, &ammo_str, scale, [145, 235, 255, 245]);

    if let Some(msg) = &ctx.message {
        let up = msg.to_ascii_uppercase();
        let tw = (up.len() as i32) * 6 * scale;
        let mx = ((w - tw) / 2).max(pad);
        let my = h - pad - 42 * scale;
        draw_panel(img, mx - 6 * scale, my - 4 * scale, tw + 12 * scale, 15 * scale, [10, 16, 24, 210], [95, 195, 245, 225]);
        draw_text(img, mx, my, &up, scale, [252, 246, 215, 250]);
    }
}

fn draw_dialogue_box(img: &mut AtlasImage, speaker: &str, body: &str, scale: i32) {
    let w = img.width as i32;
    let h = img.height as i32;
    let bw = (w * 72 / 100).min(520 * scale);
    let bh = 58 * scale;
    let bx = (w - bw) / 2;
    let by = h - bh - 56 * scale;
    draw_panel(img, bx, by, bw, bh, [12, 16, 26, 232], [115, 205, 255, 240]);
    draw_text(
        img,
        bx + 10 * scale,
        by + 8 * scale,
        &speaker.to_ascii_uppercase(),
        scale,
        [255, 215, 105, 250],
    );
    let max_chars = ((bw - 20 * scale) / (6 * scale)).max(24) as usize;
    let up_body = body.to_ascii_uppercase();
    for (line_i, chunk) in wrap_ascii(&up_body, max_chars).into_iter().take(3).enumerate() {
        draw_text(
            img,
            bx + 10 * scale,
            by + (21 + line_i as i32 * 10) * scale,
            &chunk,
            scale,
            [232, 240, 248, 245],
        );
    }
    draw_text(
        img,
        bx + bw - 92 * scale,
        by + bh - 12 * scale,
        "[ENTER/E] OK",
        scale,
        [135, 210, 245, 215],
    );
}

fn draw_pause_menu(img: &mut AtlasImage, selected: usize, scale: i32) {
    let w = img.width as i32;
    let h = img.height as i32;
    let mw = 210 * scale;
    let mh = 138 * scale;
    let mx = (w - mw) / 2;
    let my = (h - mh) / 2;
    draw_panel(img, mx, my, mw, mh, [14, 20, 32, 240], [100, 195, 250, 245]);
    draw_text(img, mx + 14 * scale, my + 12 * scale, "MANIFOLD ENGINE - PAUSED", scale, [245, 250, 255, 255]);

    let items = [
        "RESUME GAME",
        "SAVE CHECKPOINT [F5]",
        "RESTORE CHECKPOINT [F9]",
        "LEVEL SELECT (LEVEL MANAGER)",
        "SETTINGS (AUDIO & RAY TRACING)",
        "QUIT TO DESKTOP",
    ];
    for (i, label) in items.iter().enumerate() {
        let ry = my + (32 + i as i32 * 16) * scale;
        if i == selected {
            img.fill_rect(mx + 8 * scale, ry - 2 * scale, mw - 16 * scale, 12 * scale, [38, 108, 168, 225]);
        }
        let col = if i == selected { [255, 252, 220, 255] } else { [200, 215, 232, 230] };
        draw_text(img, mx + 16 * scale, ry, label, scale, col);
    }
}

fn draw_level_select(img: &mut AtlasImage, levels: &[UiLevelItem], selected: usize, scale: i32) {
    let w = img.width as i32;
    let h = img.height as i32;
    let mw = 300 * scale;
    let mh = (50 + levels.len().max(1) as i32 * 16) * scale;
    let mx = (w - mw) / 2;
    let my = (h - mh) / 2;
    draw_panel(img, mx, my, mw, mh, [14, 20, 32, 242], [110, 205, 250, 245]);
    draw_text(img, mx + 12 * scale, my + 10 * scale, "LEVEL MANAGER - SELECT LEVEL [ENTER]", scale, [245, 250, 255, 255]);
    for (i, lvl) in levels.iter().enumerate() {
        let ry = my + (28 + i as i32 * 16) * scale;
        if i == selected {
            img.fill_rect(mx + 8 * scale, ry - 2 * scale, mw - 16 * scale, 12 * scale, [38, 108, 168, 225]);
        }
        let marker = if lvl.is_current { "*" } else { " " };
        let line = format!("{marker} {} [{}]", lvl.title.to_ascii_uppercase(), lvl.mode_label.to_ascii_uppercase());
        let col = if i == selected { [255, 252, 220, 255] } else { [202, 218, 235, 230] };
        draw_text(img, mx + 12 * scale, ry, &line, scale, col);
    }
    draw_text(img, mx + 12 * scale, my + mh - 14 * scale, "[ESC] BACK TO PAUSE MENU", scale, [145, 190, 220, 215]);
}

fn draw_settings_menu(img: &mut AtlasImage, s: &UiSettingsSnapshot, selected: usize, scale: i32) {
    let w = img.width as i32;
    let h = img.height as i32;
    let mw = 280 * scale;
    let mh = 204 * scale;
    let mx = (w - mw) / 2;
    let my = (h - mh) / 2;
    draw_panel(img, mx, my, mw, mh, [14, 20, 32, 242], [110, 205, 250, 245]);
    draw_text(img, mx + 12 * scale, my + 10 * scale, "AUDIO CENTER & RENDER SETTINGS [LEFT/RIGHT]", scale, [245, 250, 255, 255]);

    let rows = [
        format!("MASTER BUS VOLUME : {:3.0}%", s.bus_volumes[0] * 100.0),
        format!("MUSIC TRACKS VOL  : {:3.0}%", s.bus_volumes[1] * 100.0),
        format!("AMBIENCE BEDS VOL : {:3.0}%", s.bus_volumes[2] * 100.0),
        format!("SPATIAL SFX VOL   : {:3.0}%", s.bus_volumes[3] * 100.0),
        format!("UI STINGERS VOL   : {:3.0}%", s.bus_volumes[4] * 100.0),
        format!("RAY TRACING       : {}", s.ray_quality_label.to_ascii_uppercase()),
        format!("UPSCALER          : {}", s.upscaler_label.to_ascii_uppercase()),
        format!("QUALITY PRESET    : {}", s.preset_label.to_ascii_uppercase()),
        format!("DEBUG G-BUFFER    : {}", s.debug_view_label.to_ascii_uppercase()),
        "BACK TO PAUSE MENU".into(),
    ];
    for (i, line) in rows.iter().enumerate() {
        let ry = my + (28 + i as i32 * 16) * scale;
        if i == selected {
            img.fill_rect(mx + 8 * scale, ry - 2 * scale, mw - 16 * scale, 12 * scale, [38, 108, 168, 225]);
        }
        let col = if i == selected { [255, 252, 220, 255] } else { [205, 220, 236, 230] };
        draw_text(img, mx + 14 * scale, ry, line, scale, col);
    }
}

fn wrap_ascii(s: &str, max_chars: usize) -> Vec<String> {
    let mut lines = Vec::new();
    let mut cur = String::new();
    for word in s.split_whitespace() {
        if !cur.is_empty() && cur.len() + 1 + word.len() > max_chars {
            lines.push(std::mem::take(&mut cur));
        }
        if !cur.is_empty() {
            cur.push(' ');
        }
        cur.push_str(word);
    }
    if !cur.is_empty() {
        lines.push(cur);
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ui_controller_navigates_settings_level_select_and_renders_rgba() {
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
                    id: "scifi_reactor_station".into(),
                    title: "Reactor".into(),
                    mode_label: "Euclidean".into(),
                    is_current: false,
                },
            ],
            ..UiRenderContext::default()
        };

        ui.handle_nav(UiNav::TogglePause, &ctx);
        assert_eq!(ui.screen, UiScreen::PauseMenu);

        // Navigate to Settings (row 4) and adjust Music volume (row 1)
        for _ in 0..4 {
            ui.handle_nav(UiNav::Down, &ctx);
        }
        ui.handle_nav(UiNav::Confirm, &ctx);
        assert_eq!(ui.screen, UiScreen::Settings);

        ui.handle_nav(UiNav::Down, &ctx);
        let cmd = ui.handle_nav(UiNav::Right, &ctx);
        assert!(matches!(cmd, Some(UiCommand::SetBusVolume { bus: AudioBus::Music, .. })));

        let rgba = ui.render_rgba(&ctx, 640, 360);
        assert_eq!(rgba.len(), 640 * 360 * 4);
        assert!(rgba.iter().any(|&b| b > 0));
    }
}
