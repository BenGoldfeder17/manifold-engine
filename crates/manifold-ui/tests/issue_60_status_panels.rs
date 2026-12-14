//! Issue 60: the Game Over / Victory panel's title and subtitle can be replaced by the game
//! (`UiRenderContext::game_over_text` / `victory_text`) or hidden (`panels.status_modal`), and the
//! built-in subtitles mention `[F9]` / `[F6]` only when the session has a `LevelManager`.
//!
//! All rows are for a 1280 x 720 overlay (`ui_scale` 2): the panel is `pw` = (1280 * 56 %)
//! .clamp(480, 720) = 716 by `ph` = 104 at (282, 308); the title is drawn at y = 308 + 24 = 332 at
//! scale 3 (24 px high, shadow 2 px below), the subtitle at y = 308 + 64 = 372 at scale 1.

use manifold_core::StatusText;
use manifold_core::view::{GameStatus, HudPanels};
use manifold_ui::{UiController, UiRenderContext};

const W: usize = 1280;
const H: usize = 720;

/// `[x0, x1) x [y0, y1)` in overlay pixels.
type Region = (usize, usize, usize, usize);

/// The whole panel, widened by the glass shadow (as in the issue 39 tests).
const MODAL: Region = (276, 1004, 304, 420);
/// The title's rows across the full width.
const TITLE_ROWS: Region = (0, W, 328, 362);
/// The subtitle's rows across the full width.
const SUB_ROWS: Region = (0, W, 368, 386);

const GAME_OVER_NO_MANAGER: &str = "OPERATOR INCAPACITATED · PRESS [ESC] FOR MENU";
const VICTORY_NO_MANAGER: &str = "EXIT PORTAL REACHED · PRESS [ESC] FOR MENU";
const GAME_OVER_WITH_MANAGER: &str = "OPERATOR INCAPACITATED · PRESS [F9] RESTORE CHECKPOINT OR [ESC] FOR MENU";
const VICTORY_WITH_MANAGER: &str = "EXIT PORTAL REACHED · PRESS [F6] FOR NEXT WORLD OR [ESC] FOR MENU";

fn text(title: &str, subtitle: &str) -> Option<StatusText> {
    Some(StatusText { title: title.into(), subtitle: subtitle.into() })
}

/// A context with the given status and no crosshair (it sits in the panel's middle).
fn status(game_status: GameStatus) -> UiRenderContext {
    UiRenderContext { game_status, crosshair: false, title: "TEST FACILITY".into(), ..UiRenderContext::default() }
}

fn render(ctx: &UiRenderContext) -> Vec<u8> {
    UiController::new().render_rgba(ctx, W as u32, H as u32)
}

fn inside(r: Region, x: usize, y: usize) -> bool {
    x >= r.0 && x < r.1 && y >= r.2 && y < r.3
}

/// Pixels inside (`want_inside`) or outside `r` that differ between `a` and `b`.
fn diff(a: &[u8], b: &[u8], r: Region, want_inside: bool) -> usize {
    (0..H)
        .flat_map(|y| (0..W).map(move |x| (x, y)))
        .filter(|&(x, y)| inside(r, x, y) == want_inside)
        .filter(|&(x, y)| {
            let i = (y * W + x) * 4;
            a[i..i + 4] != b[i..i + 4]
        })
        .count()
}

#[test]
fn custom_texts_replace_the_built_in_ones() {
    for st in [GameStatus::GameOver, GameStatus::Victory] {
        let built_in = status(st);
        let set = |t: Option<StatusText>| {
            let mut c = built_in.clone();
            match st {
                GameStatus::GameOver => c.game_over_text = t,
                _ => c.victory_text = t,
            }
            c
        };
        let frozen = render(&set(text("FROZEN", "")));
        let melted = render(&set(text("MELTED", "")));
        let base = render(&built_in);

        assert!(diff(&frozen, &base, MODAL, true) > 50, "{st:?}: a custom text replaces the built-in one");
        assert_eq!(diff(&frozen, &base, MODAL, false), 0, "{st:?}: nothing outside the panel changes");

        assert!(diff(&frozen, &melted, TITLE_ROWS, true) > 50, "{st:?}: the custom title is drawn");
        assert_eq!(diff(&frozen, &melted, TITLE_ROWS, false), 0, "{st:?}: only the title rows depend on the title");

        // A subtitle is drawn in its own rows only, and an empty one draws nothing there.
        let with_sub = render(&set(text("FROZEN", "STAY WARM")));
        assert!(diff(&frozen, &with_sub, SUB_ROWS, true) > 20, "{st:?}: the custom subtitle is drawn");
        assert_eq!(diff(&frozen, &with_sub, SUB_ROWS, false), 0, "{st:?}: only the subtitle rows depend on it");
    }
}

#[test]
fn f9_hint_only_with_a_level_manager() {
    for (st, title, without, with) in [
        (GameStatus::GameOver, "SIGNAL LOST", GAME_OVER_NO_MANAGER, GAME_OVER_WITH_MANAGER),
        (GameStatus::Victory, "SECTOR CLEARED", VICTORY_NO_MANAGER, VICTORY_WITH_MANAGER),
    ] {
        let plain = status(st);
        let managed = UiRenderContext { has_level_manager: true, ..plain.clone() };
        let a = render(&plain);
        let b = render(&managed);
        assert!(diff(&a, &b, SUB_ROWS, true) > 50, "{st:?}: the subtitle depends on the manager");
        assert_eq!(diff(&a, &b, SUB_ROWS, false), 0, "{st:?}: only the subtitle depends on the manager");

        let custom = |sub: &str, has_level_manager: bool| {
            let mut c = UiRenderContext { has_level_manager, ..plain.clone() };
            match st {
                GameStatus::GameOver => c.game_over_text = text(title, sub),
                _ => c.victory_text = text(title, sub),
            }
            render(&c)
        };
        // Without a manager: no F9 / F6. The accent colour follows the status, not the text.
        assert!(a == custom(without, false), "{st:?}: built-in text without a manager is `{without}`");
        // With one: today's text, unchanged.
        assert!(b == custom(with, false), "{st:?}: built-in text with a manager is `{with}`");
        // A game's own text is drawn as given, with or without a manager.
        assert!(custom(without, false) == custom(without, true), "{st:?}: custom text ignores the manager");
    }
}

/// FNV-1a over the overlay bytes.
fn fnv(img: &[u8]) -> u64 {
    img.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| (h ^ b as u64).wrapping_mul(0x0100_0000_01b3))
}

#[test]
fn with_a_level_manager_the_built_in_panels_are_unchanged() {
    // Hashes of the same overlays drawn by the engine before this change (F9 / F6 always shown).
    let over = UiRenderContext { has_level_manager: true, ..status(GameStatus::GameOver) };
    let won = UiRenderContext { has_level_manager: true, ..status(GameStatus::Victory) };
    assert_eq!(fnv(&render(&over)), 2025946503859833066, "Game Over");
    assert_eq!(fnv(&render(&won)), 6284215027698632404, "Victory");
}

#[test]
fn hidden_panel_draws_nothing() {
    let off = HudPanels { status_modal: false, ..HudPanels::ALL };
    let playing = render(&UiRenderContext { panels: off, ..status(GameStatus::Playing) });
    for st in [GameStatus::GameOver, GameStatus::Victory] {
        for has_level_manager in [false, true] {
            let mut ctx = UiRenderContext { panels: off, has_level_manager, ..status(st) };
            assert!(render(&ctx) == playing, "{st:?}: hidden built-in panel draws nothing");
            ctx.game_over_text = text("FROZEN", "STAY WARM");
            ctx.victory_text = text("THAWED", "WELL DONE");
            assert!(render(&ctx) == playing, "{st:?}: hidden custom panel draws nothing");
        }
    }
}

#[test]
fn long_custom_title_is_truncated() {
    for st in [GameStatus::GameOver, GameStatus::Victory] {
        let short = UiRenderContext { game_over_text: text("A", "B"), victory_text: text("A", "B"), ..status(st) };
        let long_title: String = std::iter::repeat_n("W", 200).collect();
        let long_sub: String = std::iter::repeat_n("M", 200).collect();
        let long = UiRenderContext {
            game_over_text: text(&long_title, &long_sub),
            victory_text: text(&long_title, &long_sub),
            ..short.clone()
        };
        let a = render(&short);
        let b = render(&long);
        assert!(diff(&a, &b, TITLE_ROWS, true) > 200, "{st:?}: the long title is drawn");
        assert_eq!(diff(&a, &b, MODAL, false), 0, "{st:?}: a 200-character title and subtitle stay inside the panel");
    }
}
