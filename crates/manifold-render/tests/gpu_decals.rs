//! GPU checks of placed decals (issue #31): several decals per cell on floors, ceilings and walls,
//! each at the right place and the right way round, stamped where a ray hit, and no change at
//! all in a frame without them. Skips without a hardware GPU.

use manifold_assets::{AssetRegistry, AtlasImage, DecalLook};
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::{CEIL, WALL_T, mat};
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::march::{Surf, march};
use manifold_core::view::{Camera, DecalSurface, PlacedDecal, decal_surface_at};
use manifold_core::world::{CellId, EdgeKind, LevelMeta, Pose, World};
use manifold_render::{
    BackendPreference, DebugView, FrameScene, GpuContext, RayQuality, RenderConfig, Renderer, UpscaleMode,
    create_headless_context,
};

const W: u32 = 320;
const H: u32 = 180;
const RED: [u8; 4] = [230, 20, 20, 255];
const GREEN: [u8; 4] = [20, 220, 30, 255];
const BLUE: [u8; 4] = [20, 40, 235, 255];
const YELLOW: [u8; 4] = [235, 220, 20, 255];

fn gpu() -> Option<GpuContext> {
    match create_headless_context(BackendPreference::Auto) {
        Ok(c) => Some(c),
        Err(e) => {
            manifold_render::test_support::gpu_unavailable("GPU test", &e);
            None
        }
    }
}

fn solid(c: [u8; 4]) -> AtlasImage {
    let mut img = AtlasImage::new(32, 32);
    img.fill_rect(0, 0, 32, 32, c);
    img
}

/// Quadrants: top-left red, top-right blue, bottom-left green, bottom-right yellow. Shows which
/// way up a decal is drawn and whether it is mirrored.
fn quadrants() -> AtlasImage {
    let mut img = solid(RED);
    img.fill_rect(16, 0, 16, 16, BLUE);
    img.fill_rect(0, 16, 16, 16, GREEN);
    img.fill_rect(16, 16, 16, 16, YELLOW);
    img
}

/// Registry with decals `[red, green, blue, yellow, quadrants]` (ids returned in that order).
fn registry() -> (AssetRegistry, [u8; 5]) {
    let mut reg = AssetRegistry::builtin_starter();
    let mut ids = [0u8; 5];
    for (k, (name, img)) in [
        ("red", solid(RED)),
        ("green", solid(GREEN)),
        ("blue", solid(BLUE)),
        ("yellow", solid(YELLOW)),
        ("quadrants", quadrants()),
    ]
    .into_iter()
    .enumerate()
    {
        ids[k] = reg.add_decal(name, &img, DecalLook::default()).unwrap();
    }
    (reg, ids)
}

/// The only place this file builds a `PlacedDecal`.
fn placed(cell: CellId, surface: DecalSurface, pos: [f32; 2], size: f32, decal: u8) -> PlacedDecal {
    PlacedDecal { cell, surface, pos, size: [size, size], decal, ..PlacedDecal::default() }
}

/// The only place this file builds a `FrameScene`.
fn scene(world: &World, camera: Camera) -> FrameScene<'_> {
    FrameScene { world: Some(world), camera, fog_density: 0.0, reset_history: true, ..FrameScene::default() }
}

fn render(
    ctx: &GpuContext,
    world: &World,
    reg: &AssetRegistry,
    camera: Camera,
    decals: Option<&[PlacedDecal]>,
    view: DebugView,
) -> (Vec<u8>, usize) {
    let cfg = RenderConfig {
        quality: if view == DebugView::None { RayQuality::Low } else { RayQuality::Off },
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (W, H),
        debug_view: view,
        ..RenderConfig::default()
    };
    let mut r = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(world, &LightBake::flat(world.len(), 0.35)));
    r.upload_vfx_atlases(&ctx.device, &ctx.queue, reg);
    let dropped = match decals {
        Some(d) => r.upload_placed_decals(&ctx.device, &ctx.queue, d),
        None => 0,
    };
    (r.render_to_rgba8(&ctx.device, &ctx.queue, &scene(world, camera)).0, dropped)
}

fn px(img: &[u8], x: u32, y: u32) -> [u8; 3] {
    let i = ((y * W + x) * 4) as usize;
    [img[i], img[i + 1], img[i + 2]]
}

/// The colour channel (0 = red, 1 = green, 2 = blue) that clearly dominates `p`, if any;
/// yellow counts as red + green (returns 3).
fn dominant(p: [u8; 3]) -> Option<usize> {
    let [r, g, b] = p.map(|v| v as i32);
    if r > 120 && g > 120 && b < 80 {
        return Some(3);
    }
    (0..3).find(|&c| {
        p[c] as i32 > 2 * p.iter().enumerate().filter(|&(k, _)| k != c).map(|(_, &v)| v as i32).max().unwrap() + 20
    })
}

/// Pixel `(x, y)` where world point `p` (in the camera's chart) appears, if in front.
fn project(cam: &Camera, p: [f32; 3]) -> Option<(u32, u32)> {
    let (f, r, u) = cam.basis();
    let v = [p[0] - cam.pos[0], p[1] - cam.pos[1], p[2] - cam.pos[2]];
    let dot = |a: [f32; 3]| a[0] * v[0] + a[1] * v[1] + a[2] * v[2];
    let z = dot(f);
    if z <= 1e-3 {
        return None;
    }
    let t = (cam.fov_y * 0.5).tan();
    let aspect = W as f32 / H as f32;
    let (nx, ny) = (dot(r) / (z * t * aspect), dot(u) / (z * t));
    let (x, y) = ((nx + 1.0) * 0.5 * W as f32, (1.0 - ny) * 0.5 * H as f32);
    ((0.0..W as f32).contains(&x) && (0.0..H as f32).contains(&y)).then_some((x as u32, y as u32))
}

fn changed(a: &[u8], b: &[u8]) -> Vec<(u32, u32)> {
    let mut out = Vec::new();
    for y in 0..H {
        for x in 0..W {
            if px(a, x, y) != px(b, x, y) {
                out.push((x, y));
            }
        }
    }
    out
}

/// A 3x3 room; returns the world and its cells by `(x, y)`.
fn room3() -> (World, [[CellId; 3]; 3]) {
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(3, 3, 0.0, CEIL, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, false, 1);
    let cells = [0, 1, 2].map(|x| [0, 1, 2].map(|y| r.at(x, y)));
    let w = b.finish(LevelMeta { spawn: Pose::new(r.at(1, 0), 0.5, 0.5, 0.0), ..LevelMeta::default() });
    (w, cells)
}

/// The camera in cell (1, 0) at `(0.5, 0.4)`, looking north and a little down.
fn north_camera(cells: &[[CellId; 3]; 3]) -> Camera {
    Camera {
        cell: cells[1][0],
        pos: [0.5, 0.4, 0.82],
        yaw: std::f32::consts::FRAC_PI_2,
        pitch: -0.3,
        fov_y: 64.0_f32.to_radians(),
        ..Camera::default()
    }
}

#[test]
fn three_decals_in_one_cell_two_on_the_floor_and_one_on_the_wall_show_where_they_were_put() {
    let Some(ctx) = gpu() else { return };
    let (world, cells) = room3();
    let (reg, ids) = registry();
    let cam = north_camera(&cells);
    // All three in cell (1, 2), which touches the north wall (edge 1). The camera's chart is
    // cell (1, 0): the room's cells are unit squares side by side, so cell (1, 2) is 2 north.
    let c = cells[1][2];
    let decals = [
        placed(c, DecalSurface::Floor, [0.25, 0.4], 0.3, ids[0]),
        placed(c, DecalSurface::Floor, [0.75, 0.4], 0.3, ids[2]),
        // Wall coordinates run along the edge (counter-clockwise: westward on a north wall) and up.
        placed(c, DecalSurface::Wall(1), [0.5, 0.7], 0.3, ids[1]),
    ];
    let (plain, _) = render(&ctx, &world, &reg, cam, None, DebugView::Albedo);
    let (img, dropped) = render(&ctx, &world, &reg, cam, Some(&decals), DebugView::Albedo);
    save("decals_three_in_one_cell", &img);
    save("decals_three_in_one_cell_lit", &render(&ctx, &world, &reg, cam, Some(&decals), DebugView::None).0);
    assert_eq!(dropped, 0);

    let to_cam = |p: [f32; 3]| [p[0], p[1] + 2.0, p[2]];
    let centres = [
        (to_cam([0.25, 0.4, 0.0]), 0usize),
        (to_cam([0.75, 0.4, 0.0]), 2),
        (to_cam([0.5, 1.0 - WALL_T, 0.7]), 1),
    ];
    let mut spots = Vec::new();
    for (p, channel) in centres {
        let (x, y) = project(&cam, p).expect("decal centre in view");
        assert_eq!(
            dominant(px(&img, x, y)),
            Some(channel),
            "decal at {p:?} -> pixel ({x},{y}) is {:?}",
            px(&img, x, y)
        );
        assert_ne!(dominant(px(&plain, x, y)), Some(channel));
        spots.push((x as i32, y as i32));
    }
    // Every changed pixel belongs to one of the three decals.
    let diff = changed(&plain, &img);
    assert!(diff.len() > 600, "decals cover {} px", diff.len());
    for (x, y) in diff {
        let near = spots.iter().any(|&(sx, sy)| (x as i32 - sx).abs() < 45 && (y as i32 - sy).abs() < 45);
        assert!(near, "pixel ({x},{y}) changed away from every decal");
    }
}

#[test]
fn a_decal_on_each_wall_lands_on_that_wall_unmirrored_and_on_the_ceiling_too() {
    let Some(ctx) = gpu() else { return };
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(1, 1, 0.0, CEIL, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, false, 1);
    let world = b.finish(LevelMeta { spawn: Pose::new(r.at(0, 0), 0.5, 0.5, 0.0), ..LevelMeta::default() });
    let c = r.at(0, 0);
    let (reg, ids) = registry();
    let colours = [ids[0], ids[1], ids[2], ids[3]];
    // A solid decal around eye height on each wall, and the quadrant decal above it.
    let mut decals: Vec<PlacedDecal> =
        (0..4u8).map(|e| placed(c, DecalSurface::Wall(e), [0.5, 0.4], 0.25, colours[e as usize])).collect();
    for e in 0..4u8 {
        decals.push(placed(c, DecalSurface::Wall(e), [0.5, 0.75], 0.3, ids[4]));
    }
    decals.push(placed(c, DecalSurface::Ceiling, [0.5, 0.5], 0.3, ids[4]));
    let at = |img: &[u8], (x, y): (u32, u32), dx: i32, dy: i32| {
        dominant(px(img, (x as i32 + dx) as u32, (y as i32 + dy) as u32))
    };
    for e in 0..4u8 {
        let yaw = e as f32 * std::f32::consts::FRAC_PI_2;
        let cam = Camera {
            cell: c,
            pos: [0.5, 0.5, 0.5],
            yaw,
            pitch: 0.0,
            fov_y: 70.0_f32.to_radians(),
            ..Camera::default()
        };
        let (img, _) = render(&ctx, &world, &reg, cam, Some(&decals), DebugView::Albedo);
        save(&format!("decals_wall_{e}"), &img);
        assert_eq!(
            dominant(px(&img, W / 2, H / 2)),
            Some(e as usize),
            "wall {e}: centre is {:?}",
            px(&img, W / 2, H / 2)
        );
        // The quadrant decal reads upright and unmirrored from inside the room.
        let wall_d = 0.5 - WALL_T;
        let centre = project(&cam, [0.5 + wall_d * yaw.cos(), 0.5 + wall_d * yaw.sin(), 0.75]).unwrap();
        let k = 15;
        let seen = [
            at(&img, centre, -k, -k),
            at(&img, centre, k, -k),
            at(&img, centre, -k, k),
            at(&img, centre, k, k),
        ];
        assert_eq!(
            seen,
            [Some(0), Some(2), Some(1), Some(3)],
            "wall {e}: quadrants (TL, TR, BL, BR) seen at {centre:?}"
        );
    }
    // Looking up, the ceiling decal may be turned, but it is not mirrored: clockwise on screen
    // the quadrants come in the image's clockwise order (red, blue, yellow, green).
    let cam = Camera {
        cell: c,
        pos: [0.5, 0.5, 0.5],
        yaw: std::f32::consts::FRAC_PI_2,
        pitch: 1.45,
        fov_y: 70.0_f32.to_radians(),
        ..Camera::default()
    };
    let (img, _) = render(&ctx, &world, &reg, cam, Some(&decals), DebugView::Albedo);
    save("decals_ceiling", &img);
    let centre = project(&cam, [0.5, 0.5, CEIL]).unwrap();
    let k = 10;
    let clockwise: Vec<usize> = [(-k, -k), (k, -k), (k, k), (-k, k)]
        .iter()
        .map(|&(dx, dy)| at(&img, centre, dx, dy).expect("a decal colour"))
        .collect();
    let order = [0usize, 2, 3, 1];
    let start = order.iter().position(|&c| c == clockwise[0]).unwrap();
    let rotated: Vec<usize> = (0..4).map(|i| order[(start + i) % 4]).collect();
    assert_eq!(clockwise, rotated, "ceiling decal is mirrored");
}

#[test]
fn a_decal_stamped_at_a_ray_hit_marks_that_pixel() {
    let Some(ctx) = gpu() else { return };
    let (world, cells) = room3();
    let (reg, ids) = registry();
    let cam = north_camera(&cells);
    let (plain, _) = render(&ctx, &world, &reg, cam, None, DebugView::Albedo);
    let aspect = W as f32 / H as f32;
    // Three pixels: one on the floor, one on the far wall, one on the east wall.
    for (x, y) in [(W / 2, H * 4 / 5), (W / 2, H / 3), (W * 19 / 20, H / 2)] {
        let ndc = ((x as f32 + 0.5) / W as f32 * 2.0 - 1.0, 1.0 - (y as f32 + 0.5) / H as f32 * 2.0);
        let d = cam.ray(ndc.0, ndc.1, aspect);
        let hit = march(&world, cam.cell, cam.pos, d, 30.0, 16);
        assert!(matches!(hit.surf, Surf::Floor | Surf::Wall), "pixel ({x},{y}) hits {:?}", hit.surf);
        let (surface, pos) =
            decal_surface_at(&world, hit.cell, hit.pos, hit.n).expect("a floor or wall hit gives a decal surface");
        let decal = placed(hit.cell, surface, pos, 0.12, ids[1]);
        let (img, _) = render(&ctx, &world, &reg, cam, Some(&[decal]), DebugView::Albedo);
        assert_eq!(
            dominant(px(&img, x, y)),
            Some(1),
            "stamp at ({x},{y}) on {surface:?} {pos:?}: pixel is {:?}",
            px(&img, x, y)
        );
        assert_ne!(dominant(px(&plain, x, y)), Some(1));
    }
    // A hit on nothing a decal can stick to gives no surface.
    assert!(decal_surface_at(&world, cells[1][1], [0.5, 0.5, 0.7], [0.0, 0.0, 1.0]).is_none(), "mid-air is no floor");
}

#[test]
fn frames_without_placed_decals_or_with_decals_out_of_view_are_unchanged() {
    let Some(ctx) = gpu() else { return };
    let (world, cells) = room3();
    let (reg, ids) = registry();
    let cam = north_camera(&cells);
    let behind = [
        placed(cells[0][0], DecalSurface::Wall(3), [0.5, 0.5], 0.4, ids[0]),
        placed(cells[2][0], DecalSurface::Floor, [0.5, 0.2], 0.2, ids[1]),
    ];
    for view in [DebugView::None, DebugView::Albedo] {
        let (never, _) = render(&ctx, &world, &reg, cam, None, view);
        let (empty, _) = render(&ctx, &world, &reg, cam, Some(&[]), view);
        let (out_of_view, _) = render(&ctx, &world, &reg, cam, Some(&behind), view);
        assert_eq!(changed(&never, &empty).len(), 0, "{view:?}: an empty decal list changed the frame");
        assert_eq!(changed(&never, &out_of_view).len(), 0, "{view:?}: decals out of view changed the frame");
    }
}

/// Wall decals next to a window opening stay on the wall's face: the jambs, the sill's top and
/// the lintel's underside (the slab's other faces, which report the same wall) are untouched.
#[test]
fn wall_decals_next_to_an_opening_do_not_bleed_onto_jambs_sills_or_lintels() {
    let Some(ctx) = gpu() else { return };
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(3, 3, 0.0, CEIL, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, false, 1);
    let c = r.at(1, 1);
    // Window on the north wall of the middle cell: along 0.20..0.80 (x 0.80..0.20), z 0.45..0.95.
    b.set_kind(c, 1, EdgeKind::Window);
    let world = b.finish(LevelMeta { spawn: Pose::new(c, 0.5, 0.5, 0.0), ..LevelMeta::default() });
    let (reg, ids) = registry();
    let cam = Camera {
        cell: c,
        pos: [0.5, 0.35, 0.7],
        yaw: std::f32::consts::FRAC_PI_2,
        pitch: 0.0,
        fov_y: 70.0_f32.to_radians(),
        ..Camera::default()
    };
    let decals = [
        // Over the east jamb (along 0.20), the sill top (z 0.45) and the west jamb and lintel (z 0.95).
        placed(c, DecalSurface::Wall(1), [0.15, 0.7], 0.2, ids[0]),
        placed(c, DecalSurface::Wall(1), [0.5, 0.38], 0.3, ids[1]),
        placed(c, DecalSurface::Wall(1), [0.85, 1.0], 0.2, ids[2]),
    ];
    let (plain, _) = render(&ctx, &world, &reg, cam, None, DebugView::Albedo);
    let (img, _) = render(&ctx, &world, &reg, cam, Some(&decals), DebugView::Albedo);
    save("decals_window_plain", &plain);
    save("decals_window", &img);

    // Each decal still shows on the wall's face, at its centre.
    for (p, channel) in [
        ([0.85, 1.0 - WALL_T, 0.7], 0usize),
        ([0.5, 1.0 - WALL_T, 0.38], 1),
        ([0.15, 1.0 - WALL_T, 1.0], 2),
    ] {
        let (x, y) = project(&cam, p).expect("decal centre in view");
        assert_eq!(
            dominant(px(&img, x, y)),
            Some(channel),
            "decal at {p:?} -> pixel ({x},{y}) is {:?}",
            px(&img, x, y)
        );
    }

    // What each pixel shows, from the CPU tracer: 0 = the north wall's face (normal into the
    // cell), 1 = another face of that wall's slab pieces (jamb, sill top, lintel underside),
    // 2 = anything else. Only pixels whose 3x3 neighbourhood is one class are judged, so the
    // render scale and edge pixels cannot blur the classes.
    let aspect = W as f32 / H as f32;
    let class: Vec<u8> = (0..W * H)
        .map(|i| {
            let (x, y) = (i % W, i / W);
            let ndc = ((x as f32 + 0.5) / W as f32 * 2.0 - 1.0, 1.0 - (y as f32 + 0.5) / H as f32 * 2.0);
            let hit = march(&world, cam.cell, cam.pos, cam.ray(ndc.0, ndc.1, aspect), 30.0, 16);
            match (hit.surf, hit.cell == c && hit.index == 1) {
                (Surf::Wall, true) if hit.n[1] < -0.9 => 0,
                (Surf::Wall, true) => 1,
                _ => 2,
            }
        })
        .collect();
    let interior = |x: u32, y: u32| {
        let k = class[(y * W + x) as usize];
        (x > 0 && y > 0 && x + 1 < W && y + 1 < H)
            && (0..9).all(|n| class[((y + n / 3 - 1) * W + x + n % 3 - 1) as usize] == k)
    };
    let mut changed_by_class = [0usize; 3];
    let mut side_px = 0;
    for y in 0..H {
        for x in 0..W {
            if !interior(x, y) {
                continue;
            }
            let k = class[(y * W + x) as usize] as usize;
            side_px += (k == 1) as usize;
            if px(&plain, x, y) != px(&img, x, y) {
                changed_by_class[k] += 1;
            }
        }
    }
    assert!(side_px > 300, "the jambs, sill and lintel are in view ({side_px} px)");
    assert!(changed_by_class[0] > 600, "the decals cover the wall face ({} px)", changed_by_class[0]);
    assert_eq!(changed_by_class[1], 0, "decal stripes on jambs, sill or lintel");
    assert_eq!(changed_by_class[2], 0, "decals changed pixels off the wall");
}

#[test]
fn the_per_cell_and_total_caps_drop_the_extra_decals_and_report_them() {
    let Some(ctx) = gpu() else { return };
    let (world, cells) = room3();
    let (reg, ids) = registry();
    let cam = north_camera(&cells);
    let per_cell = manifold_core::view::MAX_DECALS_PER_CELL;
    let mut many: Vec<PlacedDecal> = (0..per_cell + 5)
        .map(|k| placed(cells[1][1], DecalSurface::Floor, [0.1 + 0.02 * k as f32, 0.5], 0.05, ids[0]))
        .collect();
    many.push(placed(cells[1][2], DecalSurface::Floor, [0.5, 0.5], 0.2, ids[1]));
    let (_, dropped) = render(&ctx, &world, &reg, cam, Some(&many), DebugView::Albedo);
    assert_eq!(dropped, 5, "the decals past {per_cell} in one cell are dropped");
}

/// With `MANIFOLD_TEST_IMAGES=<dir>` set, write `img` there as `<name>.png` for a visual check.
fn save(name: &str, img: &[u8]) {
    if let Ok(dir) = std::env::var("MANIFOLD_TEST_IMAGES") {
        let png = AtlasImage { width: W, height: H, rgba: img.to_vec() }.encode_png().unwrap();
        std::fs::write(std::path::Path::new(&dir).join(format!("{name}.png")), png).unwrap();
    }
}
