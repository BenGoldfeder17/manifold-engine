//! GPU check of exit-panel visuals: an exit edge with a wall material draws its panel in that
//! material instead of the green default, and its frame tint lights only a thin band just inside
//! the opening. Builds its own one-room world. Skips when no hardware GPU is available.

use manifold_core::blueprint::LevelBlueprint;
use manifold_core::consts::EYE;
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_render::{
    BackendPreference, DebugView, FrameScene, GpuContext, RayQuality, RenderConfig, Renderer,
    UpscaleMode, create_headless_context,
};

const W: u32 = 320;
const H: u32 = 180;
const FOV_Y_DEG: f32 = 64.0;

/// Camera x inside the exit's cell (cell-local; the room is 3 cells deep, so room x 2.2 is local
/// 0.2 of the east column). The exit panel's face is at local x 1 - 0.03.
const CAM_LOCAL_X: f32 = 0.2;

/// One 3x3 room with `wall_mat`; with `exit` set, the middle of its east side is an exit carrying
/// `exit` as its extra keys (e.g. `visuals = {..}`). The camera looks east at that wall.
fn blueprint(wall_mat: &str, exit: Option<&str>) -> String {
    let exit = match exit {
        Some(extra) => format!(
            "[[exits]]\nroom = \"r\"\nside = \"east\"\noffset = 1\nexit_sign = false\n{extra}\n"
        ),
        None => String::new(),
    };
    format!(
        r#"
name = "exit visuals test"
geometry_mode = "euclidean"
fog_density = 0.0

[spawn]
room = "r"
x = {x}
y = 1.5
yaw_deg = 0.0

[[rooms]]
id = "r"
width = 3
depth = 3
floor_mat = "white_tile"
wall_mat = "{wall_mat}"
ceil_mat = "ceil_tile"
light_every = 1

{exit}
"#,
        x = 2.0 + CAM_LOCAL_X
    )
}

fn render(ctx: &GpuContext, debug_view: DebugView, src: &str) -> Vec<u8> {
    let world = LevelBlueprint::from_toml_str(src)
        .and_then(|b| b.compile())
        .expect("test blueprint compiles");
    let cells = pack_cells(&world, &LightBake::flat(world.len(), 0.35));
    let cfg = RenderConfig {
        // `Low` traces shadows only, so a change can only come from the surface itself.
        quality: RayQuality::Low,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (W, H),
        debug_view,
        ..RenderConfig::default()
    };
    let mut r = Renderer::new(
        &ctx.device,
        &ctx.queue,
        &ctx.info,
        wgpu::TextureFormat::Rgba8Unorm,
        cfg,
    );
    r.upload_cells(&ctx.device, &ctx.queue, &cells);
    let sp = world.meta.spawn;
    assert!((sp.x - CAM_LOCAL_X).abs() < 1.0e-4 && (sp.y - 0.5).abs() < 1.0e-4, "spawn {sp:?}");
    let camera = Camera {
        cell: sp.cell,
        pos: [sp.x, sp.y, EYE],
        yaw: sp.yaw,
        pitch: 0.0,
        fov_y: FOV_Y_DEG.to_radians(),
        ..Camera::default()
    };
    let scene = FrameScene {
        world: Some(&world),
        camera,
        fog_density: 0.0,
        reset_history: true,
        ..FrameScene::default()
    };
    r.render_to_rgba8(&ctx.device, &ctx.queue, &scene).0
}

fn px(img: &[u8], x: u32, y: u32) -> [u8; 3] {
    let i = ((y * W + x) * 4) as usize;
    [img[i], img[i + 1], img[i + 2]]
}

/// Mean colour of the 5x5 block around (x, y).
fn mean(img: &[u8], x: u32, y: u32) -> [f32; 3] {
    let mut s = [0.0f32; 3];
    for yy in y - 2..=y + 2 {
        for xx in x - 2..=x + 2 {
            let p = px(img, xx, yy);
            for c in 0..3 {
                s[c] += p[c] as f32 / 25.0;
            }
        }
    }
    s
}

fn dist(a: [f32; 3], b: [f32; 3]) -> f32 {
    (0..3).map(|c| (a[c] - b[c]).abs()).fold(0.0, f32::max)
}

/// Screen column of a point on the panel face (local x 0.97) at fraction `f` along the east edge
/// (local y = f); looking east, smaller y is further right.
fn panel_column(f: f32) -> u32 {
    let dx = 0.97 - CAM_LOCAL_X;
    let px_per_unit = (H as f32 / 2.0) / (FOV_Y_DEG.to_radians() / 2.0).tan();
    (W as f32 / 2.0 + (0.5 - f) / dx * px_per_unit).round() as u32
}

fn context() -> Option<GpuContext> {
    match create_headless_context(BackendPreference::Auto) {
        Ok(c) => Some(c),
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            None
        }
    }
}

#[test]
fn exit_panel_takes_the_edge_material() {
    let Some(ctx) = context() else { return };
    let albedo = DebugView::Albedo;
    let green = render(&ctx, albedo, &blueprint("plaster", Some("")));
    let styled = render(&ctx, albedo, &blueprint("plaster", Some(r#"visuals = { wall_mat = "brick" }"#)));
    let brick_wall = render(&ctx, albedo, &blueprint("brick", None));

    let (cx, cy) = (W / 2, H / 2);
    let (g, s, b) = (mean(&green, cx, cy), mean(&styled, cx, cy), mean(&brick_wall, cx, cy));
    eprintln!("panel centre albedo: default {g:?}, styled {s:?}, brick wall {b:?}");
    assert!(dist(g, s) > 40.0, "styled panel still looks like the default panel: {g:?} vs {s:?}");
    assert!(dist(s, b) < 16.0, "styled panel is not the wall material: {s:?} vs brick wall {b:?}");
    // The default panel stays the green one: green clearly above red.
    assert!(g[1] > g[0] + 20.0, "default exit panel is no longer green: {g:?}");
}

#[test]
fn exit_panel_frame_is_a_border() {
    let Some(ctx) = context() else { return };
    let lit = DebugView::None;
    let plain = render(&ctx, lit, &blueprint("plaster", Some(r#"visuals = { wall_mat = "plaster" }"#)));
    let tinted = render(
        &ctx,
        lit,
        &blueprint(
            "plaster",
            Some(r#"visuals = { wall_mat = "plaster", frame_tint = [1.0, 0.0, 0.0], frame_strength = 2.0 }"#),
        ),
    );
    let o = manifold_core::world::EdgeKind::Exit.opening().unwrap();
    let y = H / 2;
    // Just inside each side of the opening (the middle of the 0.05 band on the panel): redder.
    for f in [o.f0 + 0.025, o.f1 - 0.025] {
        let x = panel_column(f);
        for xx in x - 1..=x + 1 {
            let (p, q) = (px(&plain, xx, y), px(&tinted, xx, y));
            let dr = q[0] as i32 - p[0] as i32;
            let db = q[2] as i32 - p[2] as i32;
            assert!(dr > 20 && dr > db + 10, "band at ({xx},{y}) not redder: {p:?} -> {q:?}");
        }
    }
    // The panel's interior, from its centre to 0.1 inside each side: unchanged.
    for x in panel_column(o.f1 - 0.1)..=panel_column(o.f0 + 0.1) {
        let (p, q) = (px(&plain, x, y), px(&tinted, x, y));
        assert!(
            (0..3).all(|c| p[c].abs_diff(q[c]) <= 3),
            "panel interior at ({x},{y}) changed: {p:?} -> {q:?}"
        );
    }
}
