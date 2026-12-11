//! Issue 39: the renderer's fallback HUD (`draw_hud_rgba`, used when no `manifold-ui` overlay is
//! passed) honours `HudState::effective_panels`.

use manifold_assets::draw_hud_rgba;
use manifold_core::view::{HudPanels, HudState, PostProfile};

const W: u32 = 640;
const H: u32 = 360;

fn draw(hud: &HudState, profile: PostProfile) -> Vec<u8> {
    let mut rgba = vec![0u8; (W * H * 4) as usize];
    draw_hud_rgba(hud, profile, &mut rgba, W, H);
    rgba
}

/// Pixels with any alpha in rows `y0..y1`.
fn drawn_rows(img: &[u8], y0: u32, y1: u32) -> usize {
    (y0..y1)
        .flat_map(|y| (0..W).map(move |x| ((y * W + x) * 4 + 3) as usize))
        .filter(|&i| img[i] > 0)
        .count()
}

fn full_hud() -> HudState {
    HudState {
        title: "Test Facility".into(),
        objective_text: "Reach the exit".into(),
        status_line: "CELL 3 HP 100 AMMO 24".into(),
        message: Some("A toast".into()),
        crosshair: false,
        ..HudState::default()
    }
}

#[test]
fn the_fallback_hud_honours_the_panels() {
    // scale 1, pad 14: title and objective in rows 14..33, the toast's box from row 360 - 46 - 3,
    // the status line in rows 328..336.
    let all = draw(&full_hud(), PostProfile::CleanModern);
    assert!(drawn_rows(&all, 0, 40) > 50, "title card drawn");
    assert!(drawn_rows(&all, 300, 325) > 50, "toast drawn");
    assert!(drawn_rows(&all, 326, 340) > 50, "status line drawn");

    let none = draw(&HudState { panels: HudPanels::NONE, ..full_hud() }, PostProfile::CleanModern);
    assert!(none.iter().all(|&b| b == 0), "HudPanels::NONE draws nothing");

    let no_title = draw(
        &HudState { panels: HudPanels { title_card: false, ..HudPanels::ALL }, ..full_hud() },
        PostProfile::CleanModern,
    );
    assert_eq!(drawn_rows(&no_title, 0, 40), 0, "title card hidden");
    assert_eq!(drawn_rows(&no_title, 40, H), drawn_rows(&all, 40, H), "rest unchanged");

    let no_toast = draw(
        &HudState { panels: HudPanels { messages: false, ..HudPanels::ALL }, ..full_hud() },
        PostProfile::CleanModern,
    );
    assert_eq!(drawn_rows(&no_toast, 300, 325), 0, "toast hidden");

    // The status line is the combat line: it goes with the minimal HUD, and stays while either
    // the vitals card or the weapon dock is on.
    let minimal = draw(&HudState { minimal: true, ..full_hud() }, PostProfile::CleanModern);
    assert_eq!(drawn_rows(&minimal, 326, 340), 0, "no status line with minimal");
    assert_eq!(drawn_rows(&minimal, 0, 326), drawn_rows(&all, 0, 326), "title and toast stay");
    let dock_only = draw(
        &HudState { panels: HudPanels { vitals: false, ..HudPanels::ALL }, ..full_hud() },
        PostProfile::CleanModern,
    );
    assert!(dock_only == all, "status line stays with the weapon dock on");

    // The camcorder badge takes the title card's place and goes with it.
    let rec = draw(&full_hud(), PostProfile::RetroCamcorder);
    assert!(drawn_rows(&rec, 0, 30) > 20, "REC badge drawn");
    let rec_off = draw(
        &HudState { panels: HudPanels { title_card: false, ..HudPanels::ALL }, ..full_hud() },
        PostProfile::RetroCamcorder,
    );
    assert_eq!(drawn_rows(&rec_off, 0, 30), 0, "REC badge hidden with the title card");
}

#[test]
fn the_default_fallback_hud_is_unchanged() {
    let hud = HudState { crosshair: true, ..full_hud() };
    let a = draw(&hud, PostProfile::CleanModern);
    let b = draw(&HudState { panels: HudPanels::ALL, minimal: false, ..hud.clone() }, PostProfile::CleanModern);
    assert!(a == b);
    // FNV-1a of the same image drawn before panel switches existed
    let fnv = a.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &x| (h ^ x as u64).wrapping_mul(0x0100_0000_01b3));
    assert_eq!(fnv, 6871554893249350549, "the default fallback HUD draws the same bytes as before");
    // crosshair at the centre is not a panel: it stays with every panel off
    let none = draw(&HudState { panels: HudPanels::NONE, ..hud }, PostProfile::CleanModern);
    assert!(drawn_rows(&none, 170, 190) > 0, "crosshair stays");
    assert_eq!(drawn_rows(&none, 0, 170), 0);
}
