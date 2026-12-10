//! GPU check of per-edge visuals: a door's frame tint lights only the band around the opening,
//! and a wall-material override changes only that one wall. Skips when no hardware GPU is available.

use manifold_core::blueprint::LevelBlueprint;
use manifold_core::consts::EYE;
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_render::{
    BackendPreference, FrameScene, GpuContext, RayQuality, RenderConfig, Renderer, UpscaleMode,
    create_headless_context,
};

const W: u32 = 320;
const H: u32 = 180;

/// Two 3x3 rooms; the west room's east wall has a door at offset 1 and a solid glued wall at
/// offset 0. The camera stands in the west room looking east at both.
fn blueprint(door_visuals: &str, wall_visuals: &str) -> String {
    format!(
        r#"
name = "edge visuals test"
geometry_mode = "euclidean"
fog_density = 0.0

[spawn]
room = "west"
x = 0.4
y = 1.5
yaw_deg = 0.0

[[rooms]]
id = "west"
width = 3
depth = 3
floor_mat = "white_tile"
wall_mat = "plaster"
ceil_mat = "ceil_tile"
light_every = 1

[[rooms]]
id = "east"
width = 3
depth = 3
floor_mat = "white_tile"
wall_mat = "plaster"
ceil_mat = "ceil_tile"
light_every = 1

[[connections]]
from_room = "west"
from_side = "east"
from_offset = 1
to_room = "east"
to_side = "west"
to_offset = 1
kind = "door"
{door_visuals}

[[connections]]
from_room = "west"
from_side = "east"
from_offset = 0
to_room = "east"
to_side = "west"
to_offset = 0
kind = "wall"
{wall_visuals}
"#
    )
}

fn render(ctx: &GpuContext, quality: RayQuality, src: &str) -> Vec<u8> {
    let world = LevelBlueprint::from_toml_str(src)
        .and_then(|b| b.compile())
        .expect("test blueprint compiles");
    let cells = pack_cells(&world, &LightBake::flat(world.len(), 0.35));
    let cfg = RenderConfig {
        quality,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (W, H),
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
    let camera = Camera {
        cell: sp.cell,
        pos: [sp.x, sp.y, EYE],
        yaw: sp.yaw,
        pitch: 0.0,
        fov_y: 64.0_f32.to_radians(),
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

/// Pixels where `a` and `b` differ by more than `tol` in any channel.
fn changed(a: &[u8], b: &[u8], tol: u8) -> Vec<(u32, u32)> {
    let mut out = Vec::new();
    for y in 0..H {
        for x in 0..W {
            let (p, q) = (px(a, x, y), px(b, x, y));
            if (0..3).any(|c| p[c].abs_diff(q[c]) > tol) {
                out.push((x, y));
            }
        }
    }
    out
}

#[test]
fn frame_tint_and_wall_material_change_only_their_edge() {
    let ctx = match create_headless_context(BackendPreference::Auto) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            return;
        }
    };
    let tint = r#"visuals = { frame_tint = [1.0, 0.43, 0.0], frame_strength = 2.0 }"#;
    // `Low` traces shadows only, so a change can only come from the surface itself.
    let low = RayQuality::Low;
    let plain = render(&ctx, low, &blueprint("", ""));
    let tinted = render(&ctx, low, &blueprint(tint, ""));
    let brick = render(&ctx, low, &blueprint("", r#"visuals = { wall_mat = "brick" }"#));

    // Frame tint: a visible set of pixels changes, all of them around the doorway in the middle
    // of the view, and all of them shift toward orange (red gains at least as much as blue).
    let tint_px = changed(&plain, &tinted, 24);
    assert!(tint_px.len() > 100, "frame band should be visible ({} px changed)", tint_px.len());
    for &(x, y) in &tint_px {
        assert!(
            (W * 2 / 5..=W * 3 / 5).contains(&x),
            "tint changed a pixel outside the doorway at ({x},{y})"
        );
        let (p, q) = (px(&plain, x, y), px(&tinted, x, y));
        let dr = q[0] as i32 - p[0] as i32;
        let db = q[2] as i32 - p[2] as i32;
        assert!(dr >= db, "tint at ({x},{y}) is not orange: {p:?} -> {q:?}");
    }
    // The opening's centre (looking through the door) and the side walls are untouched.
    for (x, y) in [(W / 2, H / 2), (W / 10, H / 2), (W * 9 / 10, H / 2)] {
        assert_eq!(px(&plain, x, y), px(&tinted, x, y), "pixel ({x},{y}) changed");
    }

    // Wall material: only the glued wall at offset 0 (right of the door, before the right-hand
    // side wall) changes; the left part of the view is identical.
    let mat_px = changed(&plain, &brick, 24);
    assert!(mat_px.len() > 500, "brick wall should be visible ({} px changed)", mat_px.len());
    assert!(
        mat_px.iter().all(|&(x, _)| x > W / 2),
        "wall material leaked to the left half of the view"
    );
    assert_eq!(px(&plain, W / 10, H / 2), px(&brick, W / 10, H / 2));

    // With reflections (`High`) the glowing frame also shows up in the glossy side walls,
    // outside the doorway columns: the reflection path shades the tint too.
    let high = RayQuality::High;
    let plain_h = render(&ctx, high, &blueprint("", ""));
    let tinted_h = render(&ctx, high, &blueprint(tint, ""));
    let reflected = changed(&plain_h, &tinted_h, 12)
        .into_iter()
        .filter(|&(x, _)| !(W / 4..=W * 3 / 4).contains(&x))
        .count();
    assert!(reflected > 20, "tint not visible in reflections ({reflected} px)");
}
