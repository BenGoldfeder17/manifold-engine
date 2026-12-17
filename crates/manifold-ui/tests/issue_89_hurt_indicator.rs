//! The hurt indicator: a red arc round the screen centre on the side the damage came from
//! (`UiRenderContext::hurt_angle`), a full ring without a direction, fading with `hurt_alpha`,
//! and redrawn as part of the crosshair region (a partial overlay redraw).

use manifold_ui::{UiController, UiRenderContext};
use std::f32::consts::{FRAC_PI_2, PI};

const W: u32 = 1280;
const H: u32 = 720;

fn ctx(alpha: f32, angle: Option<f32>) -> UiRenderContext {
    UiRenderContext { title: "HURT".into(), hurt_alpha: alpha, hurt_angle: angle, ..UiRenderContext::default() }
}

/// Centre of the pixels that `b` draws differently from `a`, relative to the screen centre
/// (x to the right, y down), and how many there are.
fn changed(a: &[u8], b: &[u8]) -> (f32, f32, usize) {
    let (mut sx, mut sy, mut n) = (0.0f64, 0.0f64, 0usize);
    for (i, (p, q)) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0).enumerate() {
        if p != q {
            sx += (i as u32 % W) as f64 - W as f64 / 2.0;
            sy += (i as u32 / W) as f64 - H as f64 / 2.0;
            n += 1;
        }
    }
    if n == 0 { (0.0, 0.0, 0) } else { ((sx / n as f64) as f32, (sy / n as f64) as f32, n) }
}

#[test]
fn the_arc_sits_on_the_side_the_damage_came_from() {
    let ui = UiController::new();
    let base = ui.render_rgba(&ctx(0.0, None), W, H);
    let side = |angle: f32| changed(&base, &ui.render_rgba(&ctx(1.0, Some(angle)), W, H));

    let (x, y, n) = side(0.0);
    assert!(n > 100 && y < -30.0 && x.abs() < 3.0, "ahead is the top: {x} {y} {n}");
    let (x, y, _) = side(FRAC_PI_2);
    assert!(x > 30.0 && y.abs() < 3.0, "from the right: {x} {y}");
    let (x, y, _) = side(-FRAC_PI_2);
    assert!(x < -30.0 && y.abs() < 3.0, "from the left: {x} {y}");
    let (x, y, _) = side(PI);
    assert!(y > 30.0 && x.abs() < 3.0, "from behind is the bottom: {x} {y}");

    // Red, and inside a small square round the centre.
    let img = ui.render_rgba(&ctx(1.0, Some(0.0)), W, H);
    for (i, (p, q)) in base.as_chunks::<4>().0.iter().zip(img.as_chunks::<4>().0).enumerate() {
        if p != q {
            let (px, py) = ((i as u32 % W) as i32 - W as i32 / 2, (i as u32 / W) as i32 - H as i32 / 2);
            assert!(px.abs() < 80 && py.abs() < 80, "the indicator stays near the centre: {px} {py}");
            assert!(q[0] > q[1] && q[0] > q[2], "the indicator is red: {q:?}");
        }
    }
}

#[test]
fn without_a_direction_it_is_a_full_ring_and_without_alpha_nothing() {
    let ui = UiController::new();
    let base = ui.render_rgba(&ctx(0.0, None), W, H);
    let (x, y, n) = changed(&base, &ui.render_rgba(&ctx(1.0, None), W, H));
    assert!(n > 200 && x.abs() < 2.0 && y.abs() < 2.0, "a ring is centred: {x} {y} {n}");

    // No alpha, a non-finite alpha: nothing is drawn. A direction alone draws nothing either.
    for c in [ctx(0.0, Some(1.0)), ctx(f32::NAN, None), ctx(0.01, None)] {
        assert_eq!(changed(&base, &ui.render_rgba(&c, W, H)).2, 0);
    }
    // A non-finite direction falls back to the ring.
    let ring = ui.render_rgba(&ctx(1.0, None), W, H);
    assert_eq!(changed(&ring, &ui.render_rgba(&ctx(1.0, Some(f32::NAN)), W, H)).2, 0);

    // It does not depend on the crosshair switch.
    let no_cross = UiRenderContext { crosshair: false, ..ctx(0.0, None) };
    let hurt_no_cross = UiRenderContext { crosshair: false, ..ctx(1.0, Some(0.0)) };
    assert!(changed(&ui.render_rgba(&no_cross, W, H), &ui.render_rgba(&hurt_no_cross, W, H)).2 > 100);
}

#[test]
fn a_fading_indicator_is_a_partial_redraw_identical_to_a_full_one() {
    let mut cached = UiController::new();
    let fresh = UiController::new();
    let frames = [
        ctx(0.0, None),
        ctx(1.0, Some(0.4)),
        ctx(0.7, Some(0.4)),
        ctx(0.7, Some(-2.0)),
        ctx(0.3, None),
        ctx(0.0, None),
        UiRenderContext { crosshair: false, ..ctx(0.9, Some(3.0)) },
        UiRenderContext { crosshair: false, ..ctx(0.0, None) },
    ];
    for (i, c) in frames.iter().enumerate() {
        let got = cached.render_rgba_cached(c, W, H).to_vec();
        assert_eq!(got, fresh.render_rgba(c, W, H), "frame {i}");
    }
    assert_eq!(cached.overlay_redraw_count(), 2, "full redraws: the first frame and the crosshair switch");
    assert_eq!(cached.overlay_partial_redraw_count(), 6, "every hurt change redraws only the centre");
}
