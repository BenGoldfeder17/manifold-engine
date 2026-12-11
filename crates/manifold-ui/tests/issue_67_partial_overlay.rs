//! Issue 67: `UiController::render_rgba_cached` redraws only the parts of the overlay that
//! changed (compass, right column, crosshair, vitals, weapon dock, camcorder badge, one custom
//! element), re-running the whole drawing sequence clipped to each changed rectangle, so the
//! result is byte-identical to a full `render_rgba`. Changes to what the open screen shows
//! (messages, prompts, dialogue, menus), the size or the UI state still redraw everything.

use manifold_core::view::{HudPanels, PostProfile};
use manifold_ui::canvas::UiCanvas;
use manifold_ui::{
    UiAnchor, UiController, UiCustomElement, UiMinimapCell, UiMinimapDot, UiMinimapSnapshot, UiNav,
    UiQuestSummary, UiRenderContext,
};

const W: u32 = 1280;
const H: u32 = 720;

fn minimap() -> UiMinimapSnapshot {
    UiMinimapSnapshot {
        cells: vec![
            UiMinimapCell { dx: 0.0, dy: 0.0, is_exit: false, is_open_sky: false },
            UiMinimapCell { dx: 1.0, dy: 0.0, is_exit: false, is_open_sky: true },
            UiMinimapCell { dx: 0.0, dy: 1.0, is_exit: true, is_open_sky: false },
            UiMinimapCell { dx: -1.0, dy: -1.0, is_exit: false, is_open_sky: false },
        ],
        dots: vec![UiMinimapDot { dx: 1.0, dy: 1.0, color: [240, 80, 80], is_quest: true }],
        player_yaw: 0.0,
        mirrored: false,
    }
}

/// An in-game context with a minimap, a quest, items and two custom elements.
fn hud_context() -> UiRenderContext {
    UiRenderContext {
        title: "PARTIAL REDRAW TEST".into(),
        objective: "Reach the exit".into(),
        quests: vec![UiQuestSummary {
            id: "q1".into(),
            title: "Find the key".into(),
            objective: "Find the brass key".into(),
            completed: false,
            reward_item: None,
        }],
        minimap: Some(minimap()),
        items: vec!["KEY".into(), "LAMP".into()],
        active_music: Some("track_ambient_drone".into()),
        custom: vec![
            UiCustomElement::Label {
                anchor: UiAnchor::CenterLeft,
                offset: [0.0, -40.0],
                text: "SCORE 0".into(),
                color: [250, 220, 90],
                scale: 1.0,
            },
            UiCustomElement::Bar {
                anchor: UiAnchor::BottomCenter,
                offset: [0.0, -90.0],
                width: 300.0,
                label: "BOSS".into(),
                fraction: 0.5,
                color: [240, 80, 80],
            },
        ],
        ..UiRenderContext::default()
    }
}

/// Frame `i` of a run in which only fast fields change: heading, radar, vitals, weapon dock,
/// hitmarker, FPS / BGM pills and one custom label's text.
fn hud_frame(base: &UiRenderContext, i: usize) -> UiRenderContext {
    let mut c = base.clone();
    let f = i as f32;
    c.player_yaw = f * 0.21;
    if let Some(mm) = &mut c.minimap {
        mm.cells[0].dx = f * 0.1;
        mm.player_yaw = f * 0.21;
    }
    if i == 12 {
        // The radar disappears for a frame: the pills move up to its place.
        c.minimap = None;
    }
    c.health = 100.0 - 3.0 * f;
    c.stamina = 1.0 - f / 40.0;
    // A full battery reads `LIGHT 100%`: at scale 1 the vitals pills then reach past their card.
    c.battery = if i.is_multiple_of(9) { 1.0 } else { 0.9 - f / 100.0 };
    c.flashlight_on = i % 6 < 3;
    c.grounded = !i.is_multiple_of(5);
    c.crouched = i % 7 == 4;
    c.ammo = 24 - (i as u32 % 24);
    c.reload_progress = if i % 8 == 5 { Some(0.4) } else { None };
    c.hitmarker_alpha = if i.is_multiple_of(3) { 0.8 } else { 0.0 };
    c.fps = 50.0 + f * 3.0;
    if i % 4 == 2 {
        c.active_music = None;
    }
    if i % 10 == 9 {
        // The dock shrinks to its item-less height.
        c.items.clear();
    }
    if let UiCustomElement::Label { text, .. } = &mut c.custom[0] {
        *text = format!("SCORE {}", i * 1250);
    }
    c
}

/// Frame `i` of a camcorder run: only the elapsed time (and so the timecode) changes, across
/// the 100-minute mark where the timecode gets longer.
fn camcorder_frame(base: &UiRenderContext, i: usize) -> UiRenderContext {
    let mut c = base.clone();
    c.profile = PostProfile::RetroCamcorder;
    c.elapsed_secs = 5990.0 + i as f32 * 0.7;
    c
}

fn diff_count(a: &[u8], b: &[u8]) -> usize {
    a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0).filter(|(p, q)| p != q).count()
}

fn assert_same(got: &[u8], want: &[u8], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    assert!(got == want, "{what}: {} pixels differ from a full render_rgba", diff_count(got, want));
}

/// Feed `frames` to one controller and check every cached overlay against `render_rgba`.
fn run_frames(ui: &mut UiController, frames: &[UiRenderContext], w: u32, h: u32) {
    for (i, ctx) in frames.iter().enumerate() {
        let got = ui.render_rgba_cached(ctx, w, h).to_vec();
        let want = ui.render_rgba(ctx, w, h);
        assert_same(&got, &want, &format!("frame {i}"));
        assert_eq!(ui.cached_overlay(), Some(got.as_slice()), "frame {i}: cached_overlay");
    }
}

#[test]
fn partial_redraw_is_byte_identical_to_full() {
    let base = hud_context();
    let frames: Vec<_> = (0..30).map(|i| hud_frame(&base, i)).collect();
    let mut ui = UiController::new();
    run_frames(&mut ui, &frames, W, H);
    assert_eq!(ui.overlay_redraw_count(), 1);
    assert_eq!(ui.overlay_partial_redraw_count(), 29);
    assert_eq!(ui.overlay_revision(), 30);

    let frames: Vec<_> = (0..30).map(|i| camcorder_frame(&base, i)).collect();
    let mut ui = UiController::new();
    run_frames(&mut ui, &frames, W, H);
    assert_eq!(ui.overlay_redraw_count(), 1);
    assert_eq!(ui.overlay_partial_redraw_count(), 29);
}

#[test]
fn status_line_is_ignored() {
    let base = hud_context();
    let mut ui = UiController::new();
    let _ = ui.render_rgba_cached(&base, W, H);
    let rev = ui.overlay_revision();

    let mut only_status = base.clone();
    only_status.status_line = "CELL 12 · HP 100 · SHOT".into();
    let _ = ui.render_rgba_cached(&only_status, W, H);
    assert_eq!(ui.overlay_revision(), rev, "a new status_line alone changes nothing");

    let mut both = only_status.clone();
    both.status_line = "CELL 13 · HP 90".into();
    both.health = 90.0;
    let got = ui.render_rgba_cached(&both, W, H).to_vec();
    assert_same(&got, &ui.render_rgba(&both, W, H), "health + status_line");
    assert_eq!(ui.overlay_redraw_count(), 1);
    assert_eq!(ui.overlay_partial_redraw_count(), 1);
    assert_eq!(ui.overlay_revision(), rev + 1);
}

#[test]
fn hidden_panels_cost_nothing() {
    let mut base = hud_context();
    base.panels = HudPanels::MINIMAL;
    let frames: Vec<_> = (0..30).map(|i| hud_frame(&base, i)).collect();
    let mut ui = UiController::new();
    run_frames(&mut ui, &frames, W, H);

    // Compass, vitals and weapon dock are hidden: turning, losing health and firing change
    // nothing on screen, so nothing is redrawn and the revision stays.
    let last = frames.last().unwrap().clone();
    let (full, partial, rev) =
        (ui.overlay_redraw_count(), ui.overlay_partial_redraw_count(), ui.overlay_revision());
    let mut next = last.clone();
    next.player_yaw += 0.7;
    next.health -= 25.0;
    next.ammo -= 1;
    let got = ui.render_rgba_cached(&next, W, H).to_vec();
    assert_same(&got, &ui.render_rgba(&next, W, H), "hidden panels");
    assert_eq!(ui.overlay_revision(), rev, "no new revision");
    assert_eq!(ui.overlay_redraw_count(), full, "no full redraw");
    assert_eq!(ui.overlay_partial_redraw_count(), partial, "no partial redraw");
}

#[test]
fn pause_menu_fps_change_is_partial() {
    let base = hud_context();
    let mut ui = UiController::new();
    ui.open_pause();
    let _ = ui.render_rgba_cached(&base, W, H);
    assert_eq!(ui.overlay_redraw_count(), 1);

    // The FPS pill under the menu veil changes 4 times a second: only it is redrawn.
    let mut fps = base.clone();
    fps.fps = 37.0;
    let got = ui.render_rgba_cached(&fps, W, H).to_vec();
    assert_same(&got, &ui.render_rgba(&fps, W, H), "fps under the pause menu");
    assert_eq!(ui.overlay_redraw_count(), 1);
    assert_eq!(ui.overlay_partial_redraw_count(), 1);
    assert!(ui.overlay_dirty_rects().is_some_and(|r| !r.is_empty()));

    // The radar is in the same column.
    let mut radar = fps.clone();
    radar.minimap.as_mut().unwrap().player_yaw = 1.0;
    let got = ui.render_rgba_cached(&radar, W, H).to_vec();
    assert_same(&got, &ui.render_rgba(&radar, W, H), "radar under the pause menu");
    assert_eq!(ui.overlay_partial_redraw_count(), 2);

    // A new selection changes the menu itself.
    ui.handle_nav(UiNav::Down, &radar);
    let got = ui.render_rgba_cached(&radar, W, H).to_vec();
    assert_same(&got, &ui.render_rgba(&radar, W, H), "menu selection");
    assert_eq!(ui.overlay_redraw_count(), 2);
    assert_eq!(ui.overlay_dirty_rects(), None);

    // The pause panel shows the health, so with the menu open it is a full redraw.
    let mut hurt = radar.clone();
    hurt.health = 35.0;
    let got = ui.render_rgba_cached(&hurt, W, H).to_vec();
    assert_same(&got, &ui.render_rgba(&hurt, W, H), "health under the pause menu");
    assert_eq!(ui.overlay_redraw_count(), 3);
    assert_eq!(ui.overlay_partial_redraw_count(), 2);

    // So is a custom element under the menu.
    let mut custom = hurt.clone();
    if let UiCustomElement::Label { text, .. } = &mut custom.custom[0] {
        *text = "SCORE 99".into();
    }
    let got = ui.render_rgba_cached(&custom, W, H).to_vec();
    assert_same(&got, &ui.render_rgba(&custom, W, H), "custom element under the pause menu");
    assert_eq!(ui.overlay_redraw_count(), 4);
}

#[test]
fn nan_float_still_hits_the_cache() {
    let mut ctx = hud_context();
    ctx.custom.push(UiCustomElement::Bar {
        anchor: UiAnchor::TopCenter,
        offset: [0.0, 80.0],
        width: 200.0,
        label: "BROKEN".into(),
        fraction: f32::NAN,
        color: [90, 200, 120],
    });
    ctx.fps = f32::NAN;
    ctx.minimap.as_mut().unwrap().cells[1].dx = f32::NAN;
    let mut ui = UiController::new();
    let _ = ui.render_rgba_cached(&ctx, W, H);
    let rev = ui.overlay_revision();
    let again = ctx.clone();
    let _ = ui.render_rgba_cached(&again, W, H);
    assert_eq!(ui.overlay_revision(), rev);
    assert_eq!(ui.overlay_redraw_count(), 1);
    assert_eq!(ui.overlay_partial_redraw_count(), 0);
}

#[test]
fn slow_changes_redraw_everything() {
    let base = hud_context();
    let mut ui = UiController::new();
    let _ = ui.render_rgba_cached(&base, W, H);
    assert_eq!(ui.overlay_redraw_count(), 1);
    assert_eq!(ui.overlay_dirty_rects(), None);

    let mut steps: Vec<(&str, UiRenderContext)> = Vec::new();
    let mut msg = base.clone();
    msg.message = Some("CHECKPOINT SAVED".into());
    steps.push(("message", msg.clone()));
    let mut dialogue = msg.clone();
    dialogue.dialogue = Some(("Archivist".into(), "The stacks go on forever.".into()));
    steps.push(("dialogue", dialogue.clone()));

    let mut full = 1;
    for (what, ctx) in &steps {
        // A fast field changes in the same frame; the slow one wins.
        let mut ctx = ctx.clone();
        ctx.player_yaw += 0.3;
        let rev = ui.overlay_revision();
        let got = ui.render_rgba_cached(&ctx, W, H).to_vec();
        full += 1;
        assert_same(&got, &ui.render_rgba(&ctx, W, H), what);
        assert_eq!(ui.overlay_redraw_count(), full, "{what}");
        assert_eq!(ui.overlay_revision(), rev + 1, "{what}");
        assert_eq!(ui.overlay_dirty_rects(), None, "{what}");
    }
    assert_eq!(ui.overlay_partial_redraw_count(), 0);

    // A menu opening.
    let last = steps.last().unwrap().1.clone();
    ui.open_pause();
    let _ = ui.render_rgba_cached(&last, W, H);
    assert_eq!(ui.overlay_redraw_count(), full + 1);
    assert_eq!(ui.overlay_dirty_rects(), None);
    ui.close_menu();
    let _ = ui.render_rgba_cached(&last, W, H);
    assert_eq!(ui.overlay_redraw_count(), full + 2);

    // A size change.
    let got = ui.render_rgba_cached(&last, 1600, 900).to_vec();
    assert_same(&got, &ui.render_rgba(&last, 1600, 900), "resize");
    assert_eq!(ui.overlay_redraw_count(), full + 3);
    assert_eq!(ui.overlay_dirty_rects(), None);
    assert_eq!(ui.overlay_partial_redraw_count(), 0);
}

/// Every pixel that differs between two consecutive full renders lies inside one of the
/// rectangles reported for that change.
fn check_dirty_rects_cover(frames: &[UiRenderContext], w: u32, h: u32) {
    let mut ui = UiController::new();
    let mut prev_img = ui.render_rgba_cached(&frames[0], w, h).to_vec();
    for (i, ctx) in frames.iter().enumerate().skip(1) {
        let rev = ui.overlay_revision();
        let _ = ui.render_rgba_cached(ctx, w, h);
        let img = ui.render_rgba(ctx, w, h);
        if ui.overlay_revision() == rev {
            assert!(img == prev_img, "frame {i}: no new revision but the overlay changed");
            continue;
        }
        let rects = ui.overlay_dirty_rects().expect("partial change reports rectangles").to_vec();
        assert!(!rects.is_empty(), "frame {i}: empty rectangle list");
        for r in &rects {
            assert!(r[0] + r[2] <= w && r[1] + r[3] <= h, "frame {i}: {r:?} leaves the canvas");
        }
        for y in 0..h {
            for x in 0..w {
                let k = ((y * w + x) * 4) as usize;
                if img[k..k + 4] != prev_img[k..k + 4] {
                    let covered = rects
                        .iter()
                        .any(|r| x >= r[0] && x < r[0] + r[2] && y >= r[1] && y < r[1] + r[3]);
                    assert!(covered, "frame {i}: changed pixel ({x}, {y}) outside {rects:?}");
                }
            }
        }
        prev_img = img;
    }
}

#[test]
fn dirty_rects_cover_every_changed_pixel() {
    let base = hud_context();
    let frames: Vec<_> = (0..30).map(|i| hud_frame(&base, i)).collect();
    check_dirty_rects_cover(&frames, W, H);
    let frames: Vec<_> = (0..30).map(|i| camcorder_frame(&base, i)).collect();
    check_dirty_rects_cover(&frames, W, H);
    // Small windows use scale 1, where the vitals pills overhang their card.
    let frames: Vec<_> = (0..30).map(|i| hud_frame(&base, i)).collect();
    check_dirty_rects_cover(&frames, 640, 360);
}

#[test]
fn clip_limits_every_primitive_to_the_rectangle() {
    fn draw(c: &mut UiCanvas) {
        c.draw_glass_panel(20, 20, 200, 80, 12.0, [68, 198, 255], 178);
        c.fill_rect(5, 60, 300, 30, [200, 40, 40, 128]);
        c.fill_vgrad_rect(0, 0, 320, 200, [4, 8, 16, 178], [6, 10, 18, 206]);
        c.fill_hgrad_rounded_rect(40, 110, 180, 14, 6.0, [44, 156, 238, 225], [98, 214, 255, 240]);
        c.stroke_rounded_rect(30, 130, 120, 50, 8.0, 1.25, [200, 200, 255, 165]);
        c.fill_circle_aa(250.0, 150.0, 30.0, [255, 200, 80, 200]);
        c.stroke_circle_aa(250.0, 150.0, 40.0, 2.0, [80, 200, 255, 220]);
        c.draw_line_aa(10.0, 190.0, 310.0, 120.0, 2.4, [255, 255, 255, 240]);
        c.draw_text_crisp(60, 40, "Clipped text, g y p", 2, [244, 250, 255, 250], true);
        c.draw_text_centered(160, 170, "CENTRED", 1, [255, 248, 214, 255], true);
        c.draw_pill(180, 90, "PILL 42", 1, [12, 20, 32, 185], [84, 178, 235, 165], [172, 224, 252, 235]);
        c.draw_npc_portrait(240, 20, 64, [120, 200, 255], [60, 220, 120], "companion drone");
    }
    let (w, h) = (320u32, 200u32);
    let mut full = UiCanvas::new(w, h);
    draw(&mut full);
    for clip in [[0, 0, 320, 200], [37, 23, 101, 77], [230, 100, 200, 200], [-10, -10, 15, 15], [50, 50, 0, 10]] {
        let mut c = UiCanvas::from_rgba(w, h, vec![0u8; (w * h * 4) as usize]);
        c.set_clip(Some(clip));
        draw(&mut c);
        for y in 0..h as i32 {
            for x in 0..w as i32 {
                let k = ((y as u32 * w + x as u32) * 4) as usize;
                let inside = x >= clip[0] && x < clip[0] + clip[2] && y >= clip[1] && y < clip[1] + clip[3];
                let want: &[u8] = if inside { &full.rgba[k..k + 4] } else { &[0, 0, 0, 0] };
                assert_eq!(&c.rgba[k..k + 4], want, "clip {clip:?} pixel ({x}, {y})");
            }
        }
        // Clearing the clip draws everywhere again.
        c.set_clip(None);
        c.rgba.fill(0);
        draw(&mut c);
        assert!(c.rgba == full.rgba, "clip {clip:?} cleared");
    }
}

/// Times a full redraw against a partial one (run with `--ignored --nocapture`).
#[test]
#[ignore]
fn partial_redraw_timing_4k() {
    let base = hud_context();
    for (w, h) in [(1920u32, 1080u32), (3840, 2160)] {
        for menu in [false, true] {
            let mut ui = UiController::new();
            if menu {
                ui.open_pause();
            }
            let n = 20;
            let t0 = std::time::Instant::now();
            for i in 0..n {
                std::hint::black_box(ui.render_rgba(&hud_frame(&base, i), w, h));
            }
            let full_ms = t0.elapsed().as_secs_f64() * 1000.0 / n as f64;
            let mut ctx = base.clone();
            let _ = ui.render_rgba_cached(&ctx, w, h);
            let t1 = std::time::Instant::now();
            for i in 0..n {
                // In game the heading changes; under the pause menu the FPS pill does.
                if menu {
                    ctx.fps = 30.0 + i as f32;
                } else {
                    ctx.player_yaw = 0.05 * i as f32;
                }
                std::hint::black_box(ui.render_rgba_cached(&ctx, w, h));
            }
            let partial_ms = t1.elapsed().as_secs_f64() * 1000.0 / n as f64;
            assert_eq!(ui.overlay_redraw_count(), 1);
            println!(
                "{w}x{h} menu={menu}: full {full_ms:.2} ms, partial ({}) {partial_ms:.3} ms",
                if menu { "fps" } else { "yaw" }
            );
        }
    }
}
