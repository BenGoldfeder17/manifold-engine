//! Issue 39: every built-in HUD panel can be switched off by the game (`UiRenderContext::panels`,
//! from `HudState::effective_panels`), and switching one off leaves the rest of the overlay
//! byte-identical.
//!
//! All rectangles are for a 1280 x 720 overlay (`ui_scale` 2, `pad` 20, small text at scale 1),
//! derived from the drawing constants in `draw_ingame_hud` and its helpers, and widened by the
//! glass panel's shadow (2 px left and right, 7 px below) and the text drop shadow.

use manifold_core::view::{GameStatus, HudPanels, HudState, PostProfile};
use manifold_ui::{
    UiController, UiInteractPrompt, UiMinimapCell, UiMinimapDot, UiMinimapSnapshot, UiRenderContext,
};

const W: usize = 1280;
const H: usize = 720;

/// `[x0, x1) x [y0, y1)` in overlay pixels.
type Region = (usize, usize, usize, usize);

/// Title / objective card: `card_w` = 36 % of 1280 = 460, `card_h` = 30 * 2 = 60 at (20, 20).
/// The camcorder badge (136 x 36 plus its timecode, up to x ~ 340) sits inside it.
const TITLE: Region = (16, 486, 16, 90);
/// Compass strip: width min(130 * 2, 1280 / 4) = 260 centred on x = 640, height 32 at y = 20.
const COMPASS: Region = (506, 774, 16, 60);
/// Radar: `map_sz` = min(70 * 2, 720 / 4) = 140 at x = 1280 - 20 - 140 = 1120, y = 20.
const RADAR: Region = (1116, 1264, 16, 168);
/// BGM and FPS pills (each 14 px high, 17 px apart) under the radar, from y = 20 + 140 + 10
/// (the radar's shadow reaches y = 167).
const PILLS: Region = (1100, 1264, 168, 208);
/// Vitals card: 136 * 2 = 272 x 44 * 2 = 88 at (20, 720 - 20 - 88).
const VITALS: Region = (16, 298, 606, 712);
/// Weapon dock with an item list: 142 * 2 = 284 x 48 * 2 = 96 at (1280 - 20 - 284, 720 - 20 - 96).
const DOCK: Region = (970, 1264, 598, 712);
/// Toast "A TOAST": `pw` = 7 * 12 - 2 + 40 = 122 centred on x = 640, 36 high at y = 20 + 52.
const TOAST: Region = (575, 705, 68, 116);
/// Prompt "E" / "Collect Coin": `pw` = 34 + 142 + 52 = 228 centred, 52 high at y = 720 - 144.
const PROMPT: Region = (520, 760, 572, 640);
/// Game Over panel: `pw` = (1280 * 56 %).clamp(480, 720) = 716, `ph` = 104, centred.
const MODAL: Region = (276, 1004, 304, 420);

/// A context in which every built-in panel has something to draw.
fn full_context() -> UiRenderContext {
    UiRenderContext {
        title: "TEST FACILITY".into(),
        objective: "Reach the exit".into(),
        message: Some("A TOAST".into()),
        nearby_prompt: Some(UiInteractPrompt {
            key_hint: "E".into(),
            label: "Collect Coin".into(),
            subtitle: "Gold".into(),
            accent: [80, 220, 160],
        }),
        minimap: Some(UiMinimapSnapshot {
            cells: vec![
                UiMinimapCell { dx: 0.0, dy: 0.0, is_exit: false, is_open_sky: false },
                UiMinimapCell { dx: 1.0, dy: 0.0, is_exit: false, is_open_sky: true },
                UiMinimapCell { dx: 0.0, dy: 1.0, is_exit: true, is_open_sky: false },
            ],
            dots: vec![UiMinimapDot { dx: 1.0, dy: 1.0, color: [240, 80, 80], is_quest: true }],
            player_yaw: 0.0,
            mirrored: false,
        }),
        items: vec!["KEY".into()],
        active_music: Some("track_ambient".into()),
        ..UiRenderContext::default()
    }
}

fn render(ctx: &UiRenderContext) -> Vec<u8> {
    UiController::new().render_rgba(ctx, W as u32, H as u32)
}

fn inside(r: Region, x: usize, y: usize) -> bool {
    x >= r.0 && x < r.1 && y >= r.2 && y < r.3
}

/// Pixels with any alpha inside `r`.
fn drawn(img: &[u8], r: Region) -> usize {
    (r.2..r.3)
        .flat_map(|y| (r.0..r.1).map(move |x| (y * W + x) * 4 + 3))
        .filter(|&i| img[i] > 0)
        .count()
}

/// Pixels outside `r` that differ between `a` and `b`.
fn diff_outside(a: &[u8], b: &[u8], r: Region) -> usize {
    (0..H)
        .flat_map(|y| (0..W).map(move |x| (x, y)))
        .filter(|&(x, y)| !inside(r, x, y))
        .filter(|&(x, y)| {
            let i = (y * W + x) * 4;
            a[i..i + 4] != b[i..i + 4]
        })
        .count()
}

/// `off` draws nothing in `r` where `on` draws the panel, and is byte-identical outside `r`.
fn assert_hidden(name: &str, on: &UiRenderContext, off: &UiRenderContext, r: Region) {
    let a = render(on);
    let b = render(off);
    let before = drawn(&a, r);
    assert!(before > 200, "{name}: the panel is drawn when on ({before} pixels)");
    assert_eq!(drawn(&b, r), 0, "{name}: its region is empty when off");
    assert_eq!(diff_outside(&a, &b, r), 0, "{name}: the rest of the overlay is unchanged");
}

fn with(f: impl FnOnce(&mut HudPanels)) -> HudPanels {
    let mut p = HudPanels::ALL;
    f(&mut p);
    p
}

#[test]
fn each_panel_can_be_hidden() {
    let on = full_context();
    let off = |p: HudPanels| UiRenderContext { panels: p, ..on.clone() };

    assert_hidden("title card", &on, &off(with(|p| p.title_card = false)), TITLE);
    assert_hidden("compass", &on, &off(with(|p| p.compass = false)), COMPASS);
    assert_hidden("telemetry", &on, &off(with(|p| p.telemetry = false)), PILLS);
    assert_hidden("vitals", &on, &off(with(|p| p.vitals = false)), VITALS);
    assert_hidden("weapon dock", &on, &off(with(|p| p.weapon_dock = false)), DOCK);
    assert_hidden("messages", &on, &off(with(|p| p.messages = false)), TOAST);
    assert_hidden("interaction prompt", &on, &off(with(|p| p.interact_prompt = false)), PROMPT);

    // The pills move up into the radar's place when the radar is off: test the radar alone.
    let mut no_pills = on.clone();
    no_pills.settings.show_telemetry = false;
    let radar_off = UiRenderContext { panels: with(|p| p.minimap = false), ..no_pills.clone() };
    assert_hidden("minimap", &no_pills, &radar_off, RADAR);

    // The camcorder REC badge takes the title card's place and goes with it.
    let rec = UiRenderContext { profile: PostProfile::RetroCamcorder, ..on.clone() };
    let rec_off = UiRenderContext { panels: with(|p| p.title_card = false), ..rec.clone() };
    assert_hidden("camcorder badge", &rec, &rec_off, TITLE);

    // The Game Over panel is drawn only for GameOver / Victory; the crosshair sits in its middle.
    let over = UiRenderContext { game_status: GameStatus::GameOver, crosshair: false, ..on.clone() };
    let over_off = UiRenderContext { panels: with(|p| p.status_modal = false), ..over.clone() };
    assert_hidden("game over panel", &over, &over_off, MODAL);
    let won = UiRenderContext { game_status: GameStatus::Victory, ..over.clone() };
    let won_off = UiRenderContext { panels: with(|p| p.status_modal = false), ..won.clone() };
    assert_hidden("victory panel", &won, &won_off, MODAL);

    // Everything off leaves only the crosshair (not a panel; switched off here too).
    let none = render(&UiRenderContext { panels: HudPanels::NONE, crosshair: false, ..on.clone() });
    assert!(none.iter().skip(3).step_by(4).all(|&a| a == 0), "HudPanels::NONE draws nothing");
}

#[test]
fn minimap_needs_both_switches() {
    let mut ctx = full_context();
    ctx.settings.show_telemetry = false;
    let radar = |game_bit: bool, setting: bool| {
        let mut c = ctx.clone();
        c.panels.minimap = game_bit;
        c.settings.show_minimap = setting;
        drawn(&render(&c), RADAR)
    };
    assert!(radar(true, true) > 200, "both on: drawn");
    assert_eq!(radar(true, false), 0, "game bit on, player setting off: hidden");
    assert_eq!(radar(false, true), 0, "game bit off, player setting on: hidden");

    let pills = |game_bit: bool, setting: bool| {
        let mut c = full_context();
        c.panels.telemetry = game_bit;
        c.settings.show_telemetry = setting;
        drawn(&render(&c), PILLS)
    };
    assert!(pills(true, true) > 200, "both on: drawn");
    assert_eq!(pills(true, false), 0, "telemetry: game bit on, player setting off: hidden");
    assert_eq!(pills(false, true), 0, "telemetry: game bit off, player setting on: hidden");
}

#[test]
fn minimal_equals_the_minimal_panels() {
    let hud = HudState { minimal: true, ..HudState::default() };
    assert_eq!(hud.effective_panels(), HudPanels::MINIMAL);
    let from_state = UiRenderContext { panels: hud.effective_panels(), ..full_context() };
    let preset = UiRenderContext { panels: HudPanels::MINIMAL, ..full_context() };
    let a = render(&from_state);
    assert!(a == render(&preset), "minimal draws the same bytes as HudPanels::MINIMAL");
    // and it is what the minimal HUD always showed: no compass, radar, pills, vitals or dock
    for (name, r) in [("compass", COMPASS), ("radar", RADAR), ("vitals", VITALS), ("dock", DOCK)] {
        assert_eq!(drawn(&a, r), 0, "{name} is hidden by minimal");
    }
    for (name, r) in [("title", TITLE), ("toast", TOAST), ("prompt", PROMPT)] {
        assert!(drawn(&a, r) > 200, "{name} stays with minimal");
    }

    // AND semantics: minimal plus a game bit switched off hides that panel too.
    let hud = HudState { minimal: true, panels: with(|p| p.status_modal = false), ..HudState::default() };
    assert_eq!(hud.effective_panels(), HudPanels { status_modal: false, ..HudPanels::MINIMAL });
    let hud = HudState { minimal: false, panels: with(|p| p.vitals = false), ..HudState::default() };
    assert_eq!(hud.effective_panels(), with(|p| p.vitals = false));
}

/// FNV-1a over the overlay bytes.
fn fnv(img: &[u8]) -> u64 {
    img.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| (h ^ b as u64).wrapping_mul(0x0100_0000_01b3))
}

#[test]
fn default_is_unchanged() {
    assert_eq!(UiRenderContext::default().panels, HudPanels::ALL);
    assert_eq!(HudState::default().panels, HudPanels::ALL);
    assert_eq!(HudState::default().effective_panels(), HudPanels::ALL);
    // Hashes of the same overlays drawn by the engine before panel switches existed.
    assert_eq!(fnv(&render(&UiRenderContext::default())), 15678590753585423290,"default context");
    assert_eq!(fnv(&render(&full_context())), 12328565212306007326,"context with every panel");
}
