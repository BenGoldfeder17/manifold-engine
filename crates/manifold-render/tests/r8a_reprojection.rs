//! GPU tests for R8a: previous G-buffer retention and portal-aware pixel reprojection
//! across rotated and mirrored doorways.

use manifold_core::blueprint::LevelBlueprint;
use manifold_core::consts::EYE;
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::topo::{Xf, find_relative_xf};
use manifold_core::view::Camera;
use manifold_core::world::{NO_CELL, World};
use manifold_render::device::GpuContext;
use manifold_render::test_support::{manual_exposure, physical_context_or_skip, renderer_for};
use manifold_render::{FrameScene, GBufferSample, RayQuality, RenderConfig, Renderer, ShadingModel, UpscaleMode};
use std::f32::consts::FRAC_PI_2;

const W: u32 = 192;
const H: u32 = 108;

const TWO_DOORWAYS_TOML: &str = r#"
name = "two_doorways"
geometry_mode = "non_euclidean"
fog_density = 0.0

[spawn]
room = "a"
x = 1.5
y = 1.5
yaw_deg = 0.0

[[rooms]]
id = "a"
width = 3
depth = 3
floor_mat = "white_tile"
wall_mat = "plaster"
ceil_mat = "ceil_tile"
light_every = 1

[[rooms]]
id = "b"
width = 3
depth = 3
floor_mat = "white_tile"
wall_mat = "plaster"
ceil_mat = "ceil_tile"
light_every = 1

[[rooms]]
id = "c"
width = 3
depth = 3
floor_mat = "white_tile"
wall_mat = "plaster"
ceil_mat = "ceil_tile"
light_every = 1

[[connections]]
from_room = "a"
from_side = "east"
from_offset = 1
to_room = "b"
to_side = "south"
to_offset = 1
kind = "open"

[[connections]]
from_room = "a"
from_side = "north"
from_offset = 1
to_room = "c"
to_side = "south"
to_offset = 1
kind = "open"
flip = true
"#;

fn two_doorways_world() -> World {
    LevelBlueprint::from_toml_str(TWO_DOORWAYS_TOML).and_then(|b| b.compile()).expect("two_doorways blueprint compiles")
}

fn physical_renderer(ctx: &GpuContext, world: &World, size: (u32, u32)) -> Renderer {
    let cfg = RenderConfig {
        shading: ShadingModel::Physical,
        quality: RayQuality::High,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: size,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(ctx, cfg);
    let cells = pack_cells(world, &LightBake::flat(world.len(), 0.35));
    r.upload_cells(&ctx.device, &ctx.queue, &cells);
    r.set_denoise_capture(true);
    r
}

fn cam(cell: u32, x: f32, y: f32, yaw: f32) -> Camera {
    Camera { cell, pos: [x, y, EYE], yaw, fov_y: 64.0_f32.to_radians(), ..Camera::default() }
}

fn render_step(ctx: &GpuContext, r: &mut Renderer, world: &World, camera: Camera, reset_history: bool) {
    let scene = FrameScene {
        world: Some(world),
        camera,
        fog_density: 0.0,
        post: manual_exposure(9.0),
        reset_history,
        ..FrameScene::default()
    };
    let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
}

fn is_lit_surface(s: &GBufferSample) -> bool {
    s.surf >= 2 && s.surf != 12
}

fn step_through(world: &World, c: Camera, dx: f32, dy: f32) -> Camera {
    let np = [c.pos[0] + dx, c.pos[1] + dy, c.pos[2]];
    let edge = if np[0] > 1.0 {
        Some(0usize)
    } else if np[1] > 1.0 {
        Some(1usize)
    } else if np[0] < 0.0 {
        Some(2usize)
    } else if np[1] < 0.0 {
        Some(3usize)
    } else {
        None
    };
    let Some(e) = edge else {
        return Camera { pos: np, ..c };
    };
    let neighbour = world.cell(c.cell).edges[e].to;
    assert_ne!(neighbour, NO_CELL, "step_through exited cell {} through unlinked edge {e}", c.cell);
    let xf = find_relative_xf(world, c.cell, neighbour, 4).expect("relative xf to neighbour");
    let mapped = xf.point3(np);
    assert!(
        (0.0..=1.0).contains(&mapped[0]) && (0.0..=1.0).contains(&mapped[1]),
        "mapped position {mapped:?} outside [0, 1]^2"
    );
    Camera { cell: neighbour, pos: mapped, yaw: xf.yaw(c.yaw), mirror: c.mirror ^ xf.mirror, ..c }
}

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn len3(a: [f32; 3]) -> f32 {
    dot3(a, a).sqrt()
}

fn cur_primary_dir(cur: &Camera, x: u32, y: u32, w: u32, h: u32) -> [f32; 3] {
    let rw = w as f32;
    let rh = h as f32;
    let aspect = rw / rh;
    let ndc_x = ((x as f32 + 0.5) / rw) * 2.0 - 1.0;
    let ndc_y = 1.0 - ((y as f32 + 0.5) / rh) * 2.0;
    cur.ray(ndc_x, ndc_y, aspect)
}

fn xformed_prev_cam(world: &World, prev: Camera, cur: Camera) -> Camera {
    let xf = if prev.cell == cur.cell {
        Xf::IDENTITY
    } else {
        find_relative_xf(world, prev.cell, cur.cell, 4).expect("prev->cur relative xf")
    };
    Camera { cell: cur.cell, pos: xf.point3(prev.pos), yaw: xf.yaw(prev.yaw), mirror: prev.mirror ^ xf.mirror, ..prev }
}

/// CPU twin of `dn_reproject` step 2 for a Bilinear frame (no jitter).
fn cpu_prev_px(
    world: &World,
    prev: Camera,
    cur: Camera,
    (x, y): (u32, u32),
    t: f32,
    (w, h): (u32, u32),
) -> Option<[f32; 2]> {
    let dir = cur_primary_dir(&cur, x, y, w, h);
    let hit = [cur.pos[0] + dir[0] * t, cur.pos[1] + dir[1] * t, cur.pos[2] + dir[2] * t];
    let pcam = xformed_prev_cam(world, prev, cur);
    let (pf, pr, pu) = pcam.basis();
    let rel = sub3(hit, pcam.pos);
    let pz = dot3(rel, pf);
    if pz <= 1.0e-3 {
        return None;
    }
    let tan_half = (pcam.fov_y * 0.5).tan().max(1.0e-4);
    let aspect = (w as f32 / h as f32).max(1.0e-4);
    let ndc_x = dot3(rel, pr) / (pz * tan_half * aspect);
    let ndc_y = dot3(rel, pu) / (pz * tan_half);
    let u = 0.5 * (ndc_x + 1.0);
    let v = 0.5 * (1.0 - ndc_y);
    Some([u * w as f32, v * h as f32])
}

#[test]
fn static_camera_reprojects_every_pixel_onto_itself() {
    let Some(ctx) = physical_context_or_skip("r8a static_camera_reprojects_every_pixel_onto_itself") else {
        return;
    };
    let world = two_doorways_world();
    let mut r = physical_renderer(&ctx, &world, (W, H));

    // Room a is cells 0..9: east-middle (2, 1) = 5 looks east into b (9..18);
    // north-middle (1, 2) = 7 looks north through the mirrored doorway into c (18..27).
    let views = [
        ("rotated", cam(5, 0.5, 0.5, 0.0), 9u32..18u32),
        ("mirrored", cam(7, 0.5, 0.5, FRAC_PI_2), 18u32..27u32),
    ];

    for (label, c, beyond_cells) in views {
        render_step(&ctx, &mut r, &world, c, true);
        render_step(&ctx, &mut r, &world, c, false);

        let gb = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");
        let dn = r.read_denoise_state(&ctx.device, &ctx.queue).expect("denoise state");
        let reproj = dn.reprojection.as_ref().expect("reprojection captured");
        assert_eq!((dn.width, dn.height), (W, H));
        assert_eq!(reproj.len(), (W * H) as usize);

        let mut lit = 0usize;
        let mut exact = 0usize;
        let mut beyond = 0usize;
        for y in 0..H {
            for x in 0..W {
                let s = gb.at(x, y);
                if !is_lit_surface(s) {
                    continue;
                }
                lit += 1;
                if s.portal_steps >= 1 && beyond_cells.contains(&s.cell) {
                    beyond += 1;
                }
                let p = reproj[(y * W + x) as usize];
                let ex = x as f32 + 0.5;
                let ey = y as f32 + 0.5;
                let mask = p[3].round() as u32;
                if (p[0] - ex).abs() <= 1.0e-3 && (p[1] - ey).abs() <= 1.0e-3 && p[2] >= 0.999 && (mask & 1) != 0 {
                    exact += 1;
                }
            }
        }
        assert!(lit > 0, "{label}: expected lit pixels");
        let exact_frac = exact as f64 / lit as f64;
        let beyond_frac = beyond as f64 / lit as f64;
        assert!(exact_frac >= 0.999, "{label}: static self-reprojection {exact}/{lit} ({exact_frac:.4}) < 0.999");
        assert!(beyond_frac >= 0.20, "{label}: pixels beyond doorway {beyond}/{lit} ({beyond_frac:.4}) < 0.20");
    }
}

fn check_motion_reprojection(
    ctx: &GpuContext,
    world: &World,
    cam1: Camera,
    cam2: Camera,
    min_accept_frac: f64,
    label: &str,
) {
    let mut r = physical_renderer(ctx, world, (W, H));
    render_step(ctx, &mut r, world, cam1, true);
    render_step(ctx, &mut r, world, cam2, false);

    let gb = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");
    let dn = r.read_denoise_state(&ctx.device, &ctx.queue).expect("denoise state");
    let reproj = dn.reprojection.as_ref().expect("reprojection captured");

    let mut inside = 0usize;
    let mut accepted = 0usize;
    let mut max_err = 0.0f32;
    for y in 0..H {
        for x in 0..W {
            let s = gb.at(x, y);
            if !is_lit_surface(s) {
                continue;
            }
            let Some(exp) = cpu_prev_px(world, cam1, cam2, (x, y), s.t, (W, H)) else {
                continue;
            };
            if exp[0] < 1.0 || exp[0] > W as f32 - 1.0 || exp[1] < 1.0 || exp[1] > H as f32 - 1.0 {
                continue;
            }
            inside += 1;
            let got = reproj[(y * W + x) as usize];
            let err = ((got[0] - exp[0]).powi(2) + (got[1] - exp[1]).powi(2)).sqrt();
            max_err = max_err.max(err);
            assert!(
                err <= 0.02,
                "{label}: px ({x}, {y}) cell {} surf {} gpu prev_px=({}, {}) vs cpu=({}, {}), err={err:.4}",
                s.cell,
                s.surf,
                got[0],
                got[1],
                exp[0],
                exp[1]
            );
            if got[2] > 0.5 {
                accepted += 1;
            }
        }
    }
    assert!(inside > 100, "{label}: expected >100 inside pixels, got {inside}");
    let accept_frac = accepted as f64 / inside as f64;
    eprintln!("{label}: inside={inside} accepted={accepted} ({:.2}%) max_err={max_err:.5}", accept_frac * 100.0);
    assert!(
        accept_frac >= min_accept_frac,
        "{label}: acceptance {accepted}/{inside} ({accept_frac:.4}) < {min_accept_frac}"
    );
}

#[test]
fn sideways_motion_matches_the_projection() {
    let Some(ctx) = physical_context_or_skip("r8a sideways_motion_matches_the_projection") else {
        return;
    };
    let world = two_doorways_world();
    let cam1 = cam(5, 0.5, 0.5, 0.0);
    let (_, right, _) = cam1.basis();
    let cam2 = Camera { pos: [cam1.pos[0] + right[0] * 0.03, cam1.pos[1] + right[1] * 0.03, cam1.pos[2]], ..cam1 };
    check_motion_reprojection(&ctx, &world, cam1, cam2, 0.97, "sideways_motion");
}

#[test]
fn crossing_the_rotated_doorway_keeps_history() {
    let Some(ctx) = physical_context_or_skip("r8a crossing_the_rotated_doorway_keeps_history") else {
        return;
    };
    let world = two_doorways_world();
    let cam1 = cam(5, 0.9, 0.5, 0.0);
    let cam2 = step_through(&world, cam1, 0.15, 0.0);
    assert!((9..18).contains(&cam2.cell), "expected camera in room b, got cell {}", cam2.cell);
    assert!((cam2.yaw - cam1.yaw).abs() > 0.5, "expected yaw turn across rotated doorway");
    check_motion_reprojection(&ctx, &world, cam1, cam2, 0.90, "cross_rotated");
}

#[test]
fn crossing_the_mirrored_doorway_keeps_history() {
    let Some(ctx) = physical_context_or_skip("r8a crossing_the_mirrored_doorway_keeps_history") else {
        return;
    };
    let world = two_doorways_world();
    let cam1 = cam(7, 0.5, 0.9, FRAC_PI_2);
    let cam2 = step_through(&world, cam1, 0.0, 0.15);
    assert!((18..27).contains(&cam2.cell), "expected camera in room c, got cell {}", cam2.cell);
    assert_ne!(cam2.mirror, cam1.mirror, "expected mirror bit toggle across flipped doorway");
    check_motion_reprojection(&ctx, &world, cam1, cam2, 0.90, "cross_mirrored");
}

#[test]
fn disocclusion_is_rejected() {
    let Some(ctx) = physical_context_or_skip("r8a disocclusion_is_rejected") else {
        return;
    };
    let world = two_doorways_world();
    let mut r = physical_renderer(&ctx, &world, (W, H));

    // 0.6 cells west of the rotated doorway (x = 0.4 in a's east-middle cell 5), strafe 0.08 cells.
    let cam1 = cam(5, 0.4, 0.5, 0.0);
    let (_, right, _) = cam1.basis();
    let cam2 = Camera { pos: [cam1.pos[0] + right[0] * 0.08, cam1.pos[1] + right[1] * 0.08, cam1.pos[2]], ..cam1 };

    render_step(&ctx, &mut r, &world, cam1, true);
    let gb1 = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer frame 1");

    render_step(&ctx, &mut r, &world, cam2, false);
    let gb2 = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer frame 2");
    let dn2 = r.read_denoise_state(&ctx.device, &ctx.queue).expect("denoise state frame 2");
    let reproj = dn2.reprojection.as_ref().expect("reprojection captured");

    let pcam = xformed_prev_cam(&world, cam1, cam2);
    let mut disoccluded = 0usize;
    let mut checked_taps = 0usize;
    for y in 0..H {
        for x in 0..W {
            let s2 = gb2.at(x, y);
            if !is_lit_surface(s2) {
                continue;
            }
            let dir2 = cur_primary_dir(&cam2, x, y, W, H);
            let x_cur = [
                cam2.pos[0] + dir2[0] * s2.t,
                cam2.pos[1] + dir2[1] * s2.t,
                cam2.pos[2] + dir2[2] * s2.t,
            ];
            let t_exp = len3(sub3(x_cur, pcam.pos));
            if t_exp <= 1.0e-3 {
                continue;
            }

            let rp = reproj[(y * W + x) as usize];
            if rp[0] >= 0.0 && rp[1] >= 0.0 {
                let nx = (rp[0] - 0.5).round() as i32;
                let ny = (rp[1] - 0.5).round() as i32;
                if nx >= 0 && ny >= 0 && nx < W as i32 && ny < H as i32 {
                    let s1 = gb1.at(nx as u32, ny as u32);
                    if is_lit_surface(s1) && (s1.t - t_exp).abs() > 0.1 * t_exp {
                        disoccluded += 1;
                    }
                }
            }

            let mask = rp[3].round() as u32;
            if mask == 0 {
                continue;
            }
            let bx = (rp[0] - 0.5).floor() as i32;
            let by = (rp[1] - 0.5).floor() as i32;
            for k in 0..4u32 {
                if (mask & (1u32 << k)) == 0 {
                    continue;
                }
                let qx = bx + (k & 1) as i32;
                let qy = by + ((k >> 1) & 1) as i32;
                assert!(qx >= 0 && qy >= 0 && qx < W as i32 && qy < H as i32);
                let s1 = gb1.at(qx as u32, qy as u32);
                let rel_diff = (s1.t - t_exp).abs() / t_exp;
                assert!(
                    rel_diff <= 0.1,
                    "accepted disoccluded tap ({qx},{qy}) for px ({x},{y}): t_prev={:.4}, t_exp={t_exp:.4}, rel={rel_diff:.4}",
                    s1.t
                );
                checked_taps += 1;
            }
        }
    }
    eprintln!("disocclusion: disoccluded_px={disoccluded} accepted_taps_checked={checked_taps}");
    assert!(disoccluded >= 20, "expected >= 20 disoccluded pixels, got {disoccluded}");
    assert!(checked_taps > 100, "expected valid accepted taps in scene, got {checked_taps}");
}

#[test]
fn reset_and_size_change_drop_history() {
    let Some(ctx) = physical_context_or_skip("r8a reset_and_size_change_drop_history") else {
        return;
    };
    let world = two_doorways_world();
    let mut r = physical_renderer(&ctx, &world, (W, H));
    let c = cam(5, 0.5, 0.5, 0.0);

    // Two normal frames -> history active.
    render_step(&ctx, &mut r, &world, c, true);
    render_step(&ctx, &mut r, &world, c, false);
    let dn2 = r.read_denoise_state(&ctx.device, &ctx.queue).expect("frame 2 state");
    let active_px = dn2.reprojection.as_ref().unwrap().iter().filter(|p| p[2] > 0.5).count();
    assert!(active_px > (W * H / 2) as usize, "expected active history after 2 frames, got {active_px}");

    // Frame with reset_history: true -> weight sum 0 everywhere.
    render_step(&ctx, &mut r, &world, c, true);
    let dn3 = r.read_denoise_state(&ctx.device, &ctx.queue).expect("frame 3 state");
    assert!(
        dn3.reprojection.as_ref().unwrap().iter().all(|p| p[2] == 0.0),
        "reset_history: true must drop history everywhere"
    );

    // Frame after changing output_size to (160, 90) -> weight sum 0 everywhere.
    r.config.output_size = (160, 90);
    render_step(&ctx, &mut r, &world, c, false);
    let dn4 = r.read_denoise_state(&ctx.device, &ctx.queue).expect("frame 4 state");
    assert_eq!((dn4.width, dn4.height), (160, 90));
    assert!(dn4.reprojection.as_ref().unwrap().iter().all(|p| p[2] == 0.0), "size change must drop history everywhere");

    // Next frame at the new size -> history active again.
    render_step(&ctx, &mut r, &world, c, false);
    let dn5 = r.read_denoise_state(&ctx.device, &ctx.queue).expect("frame 5 state");
    let active_after = dn5.reprojection.as_ref().unwrap().iter().filter(|p| p[2] > 0.5).count();
    assert!(active_after > (160 * 90 / 2) as usize, "expected history back after size change, got {active_after}");
}

#[test]
fn stylised_mode_allocates_nothing() {
    let Some(ctx) = physical_context_or_skip("r8a stylised_mode_allocates_nothing") else {
        return;
    };
    let world = two_doorways_world();
    let cfg = RenderConfig {
        shading: ShadingModel::Stylised,
        quality: RayQuality::High,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (W, H),
        ..RenderConfig::default()
    };
    let mut r = renderer_for(&ctx, cfg);
    let cells = pack_cells(&world, &LightBake::flat(world.len(), 0.35));
    r.upload_cells(&ctx.device, &ctx.queue, &cells);
    r.set_denoise_capture(true);

    let c = cam(5, 0.5, 0.5, 0.0);
    render_step(&ctx, &mut r, &world, c, true);
    render_step(&ctx, &mut r, &world, c, false);

    assert!(r.read_denoise_state(&ctx.device, &ctx.queue).is_none());
    let rep = r.memory_report();
    let prev_entries: Vec<&str> =
        rep.entries.iter().map(|e| e.label.as_str()).filter(|l| l.starts_with("manifold-denoise-prev")).collect();
    assert!(prev_entries.is_empty(), "stylised mode allocated denoise prev targets: {prev_entries:?}");
}
