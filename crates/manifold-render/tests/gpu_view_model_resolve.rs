//! A first-person view model in the resolve pass and the TSR upscaler: its pixels reach the
//! upscaler as the nearest depth with zero motion, the upscaler's closest-depth velocity
//! dilation does not carry motion across the view model's outline in either direction, and the
//! screen-space contact AO and the bilateral filter do not pair view-model pixels with world
//! pixels. World pixels away from the view model are unchanged. Skips without a hardware GPU.
//!
//! Set `MANIFOLD_R1_OUT=<dir>` to also write the rendered PNGs.

use manifold_assets::{
    AssetRegistry, CoordSpace, INST_FLAG_VIEWMODEL, MeshAsset, MeshGpuFrame, MeshNode, MeshTilt, PartBuilder,
    starter::MeshPlacement,
};
use manifold_core::blueprint::LevelBlueprint;
use manifold_core::consts::{EYE, WALL_T};
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{Pose, World};
use manifold_render::{
    BackendPreference, DebugView, FrameScene, GBufferReadback, GpuContext, QualityPreset, RayQuality, RenderConfig,
    Renderer, ResolvedReadback, UpscaleMode, create_headless_context,
};

const W: u32 = 480;
const H: u32 = 270;
const NORTH: f32 = std::f32::consts::FRAC_PI_2;

fn gpu() -> Option<GpuContext> {
    match create_headless_context(BackendPreference::Auto) {
        Ok(c) => Some(c),
        Err(e) => {
            manifold_render::test_support::gpu_unavailable("GPU test", &e);
            None
        }
    }
}

/// A `width` x `depth` room with brick walls (textured, so a smear shows).
fn room(width: u32, depth: u32) -> World {
    let toml = format!(
        "name = \"view model resolve\"\ngeometry_mode = \"euclidean\"\nfog_density = 0.0\n[spawn]\nroom = \"r\"\nx = 0.5\ny = 0.5\n\
         [[rooms]]\nid = \"r\"\nwidth = {width}\ndepth = {depth}\nfloor_mat = \"white_tile\"\nwall_mat = \"brick\"\n"
    );
    LevelBlueprint::from_toml_str(&toml).and_then(|b| b.compile()).expect("test world")
}

fn cell_at(world: &World, x: u32, y: u32) -> u32 {
    let mut c = world.meta.spawn.cell;
    for _ in 0..y {
        c = world.cell(c).edges[1].to;
    }
    for _ in 0..x {
        c = world.cell(c).edges[0].to;
    }
    c
}

/// A gun: a long light-grey body along +x, a sight on top and a box on its left side.
fn registry() -> AssetRegistry {
    let mut reg = AssetRegistry::builtin_starter();
    let mut pb = PartBuilder::new(0);
    pb.add_box([-0.1, -0.04, 0.0], [0.6, 0.04, 0.08], [0.85, 0.85, 0.85, 1.0], 0.4, 0.0);
    pb.add_box([0.05, -0.015, 0.08], [0.15, 0.015, 0.1], [0.9, 0.5, 0.1, 1.0], 0.4, 0.0);
    pb.add_box([0.1, 0.04, 0.02], [0.3, 0.08, 0.06], [0.1, 0.6, 0.9, 1.0], 0.4, 0.0);
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    let gun = MeshAsset::finish_full(
        "gun",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        vec![],
        vec![],
        0.06,
    );
    reg.add_mesh(gun, false).unwrap();
    reg
}

/// The gun held as a view model by `camera` (forward 0.25, right 0.1, down 0.1).
fn placement(camera: &Camera) -> MeshPlacement<'static> {
    let (f, r, u) = camera.basis();
    let p = [0, 1, 2].map(|k| camera.pos[k] + f[k] * 0.25 + r[k] * 0.1 - u[k] * 0.1);
    let pose = Pose { cell: camera.cell, x: p[0], y: p[1], yaw: camera.yaw, mirror: camera.mirror };
    MeshPlacement {
        mesh_id: "gun",
        pose,
        z_offset: p[2],
        tilt: MeshTilt::new(camera.pitch, camera.roll),
        view_model: true,
        ..Default::default()
    }
}

fn frame_scene<'a>(world: &'a World, camera: Camera, meshes: Option<&'a MeshGpuFrame>, reset: bool) -> FrameScene<'a> {
    FrameScene {
        world: Some(world),
        camera,
        meshes,
        sky: world.meta.sky,
        fog_density: 0.0,
        reset_history: reset,
        ..FrameScene::default()
    }
}

fn renderer(ctx: &GpuContext, world: &World, upscale_mode: UpscaleMode) -> Renderer {
    let cfg = RenderConfig {
        quality: RayQuality::High,
        upscale_mode,
        quality_preset: QualityPreset::NativeAA,
        rcas_sharpness: 0.0,
        output_size: (W, H),
        max_render_height: 0,
        debug_view: DebugView::None,
        ..RenderConfig::default()
    };
    let mut r = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(world, &LightBake::flat(world.len(), 0.5)));
    r
}

fn camera(cell: u32, pos: [f32; 3], yaw: f32) -> Camera {
    Camera { cell, pos, yaw, pitch: -0.05, fov_y: 60.0_f32.to_radians(), ..Camera::default() }
}

fn save(name: &str, img: &[u8]) {
    let Some(dir) = std::env::var_os("MANIFOLD_R1_OUT") else { return };
    let dir = std::path::PathBuf::from(dir);
    std::fs::create_dir_all(&dir).unwrap();
    let img = manifold_assets::AtlasImage { width: W, height: H, rgba: img.to_vec() };
    std::fs::write(dir.join(name), img.encode_png().unwrap()).unwrap();
}

struct Shot {
    rgba: Vec<u8>,
    g: GBufferReadback,
    res: ResolvedReadback,
}

impl Shot {
    fn view_model_mask(&self) -> Vec<bool> {
        self.g
            .samples
            .iter()
            .map(|s| s.mesh_hit().is_some_and(|(i, _)| self.g.instances[i as usize].meta[2] & INST_FLAG_VIEWMODEL != 0))
            .collect()
    }
}

/// Renders `cams` in order with one renderer (history kept after the first frame), the gun held
/// as a view model when `gun`; returns the last frame.
fn run(ctx: &GpuContext, world: &World, mode: UpscaleMode, cams: &[Camera], gun: bool, name: &str) -> Shot {
    let reg = registry();
    let mut r = renderer(ctx, world, mode);
    let mut rgba = Vec::new();
    for (k, cam) in cams.iter().enumerate() {
        let frame = reg.build_gpu_frame(world, &[placement(cam)]);
        let meshes = gun.then_some(&frame);
        rgba = r.render_to_rgba8(&ctx.device, &ctx.queue, &frame_scene(world, *cam, meshes, k == 0)).0;
    }
    save(&format!("{name}.png"), &rgba);
    Shot {
        rgba,
        g: r.read_gbuffer(&ctx.device, &ctx.queue).unwrap(),
        res: r.read_resolved(&ctx.device, &ctx.queue).unwrap(),
    }
}

/// Chebyshev distance (in pixels, capped at `cap`) from every pixel to the nearest `true` pixel
/// of `mask`.
fn distance_to(mask: &[bool], cap: i32) -> Vec<i32> {
    (0..(W * H) as usize)
        .map(|i| {
            let (x, y) = ((i as u32 % W) as i32, (i as u32 / W) as i32);
            (0..=cap)
                .find(|&r| {
                    (-r..=r).any(|dy| {
                        (-r..=r).any(|dx| {
                            let (nx, ny) = (x + dx, y + dy);
                            nx >= 0
                                && ny >= 0
                                && nx < W as i32
                                && ny < H as i32
                                && mask[(ny as u32 * W + nx as u32) as usize]
                        })
                    })
                })
                .unwrap_or(cap + 1)
        })
        .collect()
}

fn lum(img: &[u8], i: usize) -> f32 {
    (img[i * 4] as f32 + img[i * 4 + 1] as f32 + img[i * 4 + 2] as f32) / 3.0
}

/// Mean absolute brightness difference (0..255) of two images over the pixels `sel` picks.
fn mean_diff(a: &[u8], b: &[u8], sel: impl Fn(usize) -> bool) -> (f32, usize) {
    let (mut sum, mut n) = (0.0, 0usize);
    for i in 0..(W * H) as usize {
        if sel(i) {
            sum += (lum(a, i) - lum(b, i)).abs();
            n += 1;
        }
    }
    (sum / n.max(1) as f32, n)
}

/// A camera turning to the right by `step` radians a frame, `frames` frames, from `cam`.
fn turning(cam: Camera, step: f32, frames: usize) -> Vec<Camera> {
    (0..frames).map(|k| Camera { yaw: cam.yaw - step * k as f32, ..cam }).collect()
}

#[test]
fn resolve_hands_view_model_pixels_to_the_upscaler_as_nearest_with_zero_motion() {
    let Some(ctx) = gpu() else { return };
    let world = room(3, 3);
    let start = camera(cell_at(&world, 1, 1), [0.5, 0.4, EYE], NORTH);
    let cams = turning(start, 0.05, 2);
    let gun = run(&ctx, &world, UpscaleMode::Bilinear, &cams, true, "resolve_gun");
    let bare = run(&ctx, &world, UpscaleMode::Bilinear, &cams, false, "resolve_bare");
    let vm = gun.view_model_mask();
    let n_vm = vm.iter().filter(|&&v| v).count();
    assert!(n_vm > 1500, "the view model is too small to test ({n_vm} px)");
    let res = &gun.res;
    let bad_vm = (0..vm.len()).filter(|&i| vm[i] && (res.depth[i] != 0.0 || res.motion[i] != [0.0, 0.0])).count();
    assert_eq!(bad_vm, 0, "{bad_vm} of {n_vm} view-model pixels are not handed over as depth 0 with zero motion");
    let bad_world = (0..vm.len()).filter(|&i| !vm[i] && res.depth[i] <= 0.0).count();
    assert_eq!(bad_world, 0, "{bad_world} world pixels have depth 0 (reserved for view models)");
    let moving = (0..vm.len()).filter(|&i| !vm[i] && res.motion[i][0].abs() > 0.01).count();
    assert!(moving > 50_000, "control: the world moves ({moving} px)");
    // Far from the view model (more than 4 px away) the resolved colour, depth and motion are
    // exactly those of the same frames without it.
    let dist = distance_to(&vm, 4);
    let far: Vec<usize> = (0..vm.len()).filter(|&i| dist[i] > 4).collect();
    assert!(far.len() > (W * H) as usize / 2);
    let changed = far
        .iter()
        .filter(|&&i| {
            res.color[i] != bare.res.color[i]
                || res.depth[i] != bare.res.depth[i]
                || res.motion[i] != bare.res.motion[i]
        })
        .count();
    assert_eq!(changed, 0, "{changed} of {} pixels far from the view model changed in the resolve pass", far.len());
}

#[test]
fn view_model_edge_is_not_darkened_or_blended_by_a_nearer_wall() {
    let Some(ctx) = gpu() else { return };
    // The camera 5 cm (0.025 cells) from a wall, and at the same place in a deeper room where
    // that wall is not there: the view model is lit the same in both (it takes no secondary
    // rays), so with no contact AO or filtering across its outline its pixels match exactly.
    let at_wall = room(3, 3);
    let open = room(3, 4);
    let pos = [0.5, 1.0 - WALL_T - 0.025, EYE];
    let a = run(
        &ctx,
        &at_wall,
        UpscaleMode::Bilinear,
        &[camera(cell_at(&at_wall, 1, 2), pos, NORTH)],
        true,
        "edge_at_wall",
    );
    let b = run(&ctx, &open, UpscaleMode::Bilinear, &[camera(cell_at(&open, 1, 2), pos, NORTH)], true, "edge_open");
    let vm = a.view_model_mask();
    assert_eq!(vm, b.view_model_mask(), "the view model covers the same pixels");
    let world_mask: Vec<bool> = vm.iter().map(|v| !v).collect();
    let to_world = distance_to(&world_mask, 4);
    let lum_hdr = |c: [f32; 3]| (c[0] + c[1] + c[2]) / 3.0;
    let (mut edge, mut inner, mut edge_dark, mut inner_diff) = (0usize, 0usize, 0usize, 0usize);
    let mut worst = 0.0f32;
    for i in 0..vm.len() {
        if !vm[i] {
            continue;
        }
        let (ca, cb) = (lum_hdr(a.res.color[i]), lum_hdr(b.res.color[i]));
        if to_world[i] > 3 {
            inner += 1;
            inner_diff += (a.res.color[i] != b.res.color[i]) as usize;
        } else {
            edge += 1;
            let rel = (cb - ca) / cb.max(1e-4);
            worst = worst.max(rel);
            edge_dark += (rel > 0.02) as usize;
        }
    }
    eprintln!(
        "edge {edge} px: {edge_dark} darker by >2% at the wall (worst {:.1}%); inner {inner} px, {inner_diff} differ",
        worst * 100.0
    );
    assert!(inner > 500 && edge > 300);
    assert_eq!(inner_diff, 0, "premise: the view model's inner pixels are lit the same in both rooms");
    assert_eq!(edge_dark, 0, "{edge_dark} of {edge} view-model edge pixels are darkened by the wall behind them");
}

#[test]
fn tsr_does_not_carry_motion_across_the_view_model_outline_when_the_camera_turns() {
    let Some(ctx) = gpu() else { return };
    let world = room(3, 3);
    let tsr = UpscaleMode::TsrRcas;
    // Open room: world pixels around the gun (the rim) against the same frames without the gun.
    let start = camera(cell_at(&world, 1, 1), [0.5, 0.4, EYE], NORTH + 0.2);
    let cams = turning(start, 0.04, 8);
    let gun = run(&ctx, &world, tsr, &cams, true, "tsr_open_gun");
    let bare = run(&ctx, &world, tsr, &cams, false, "tsr_open_bare");
    let vm = gun.view_model_mask();
    let dist = distance_to(&vm, 12);
    // Rim pixels whose world point was behind the gun in the previous frame (disoccluded).
    let trailing = |i: usize| {
        let mv = bare.res.motion[i];
        let px = (i as u32 % W) as f32 + 0.5 + mv[0] * W as f32;
        let py = (i as u32 / W) as f32 + 0.5 + mv[1] * H as f32;
        (-1..=1).any(|dy| {
            (-1..=1).any(|dx| {
                let (x, y) = (px as i32 + dx, py as i32 + dy);
                x >= 0 && y >= 0 && x < W as i32 && y < H as i32 && vm[(y as u32 * W + x as u32) as usize]
            })
        })
    };
    // Measured on this machine: before the fix rim 4.5, trailing 12.5; after it 0.4 and 4.8.
    let (rim, n_rim) = mean_diff(&gun.rgba, &bare.rgba, |i| dist[i] == 1 && !trailing(i));
    let (trail, n_trail) = mean_diff(&gun.rgba, &bare.rgba, |i| dist[i] == 1 && trailing(i));
    let (far, n_far) = mean_diff(&gun.rgba, &bare.rgba, |i| dist[i] > 12);
    eprintln!(
        "open room, gun vs no gun (mean |diff| 0..255): rim {rim:.2} ({n_rim} px), disoccluded rim {trail:.2} ({n_trail} px), far {far:.3} ({n_far} px)"
    );
    assert!(n_rim > 100 && n_trail > 100 && n_far > (W * H) as usize / 2);
    assert!(rim < 1.5, "the world around the gun takes the gun's zero motion (ghost rim): {rim:.2}");
    assert!(trail < 8.0, "the gun's colour stays behind where it uncovers the world: {trail:.2}");
    assert!(far < 0.1, "the image far from the gun changed: {far:.3}");

    // At a wall: the gun's edge pixels while turning against a static camera at the last pose.
    // Before the fix they took the nearer wall's motion and smeared (5.3); after it 1.1.
    let pos = [0.5, 1.0 - WALL_T - 0.025, EYE];
    let start = camera(cell_at(&world, 1, 2), pos, NORTH + 0.2);
    let cams = turning(start, 0.04, 8);
    let still = vec![*cams.last().unwrap(); 8];
    let moving = run(&ctx, &world, tsr, &cams, true, "tsr_wall_turning");
    let steady = run(&ctx, &world, tsr, &still, true, "tsr_wall_still");
    let vm = moving.view_model_mask();
    let world_mask: Vec<bool> = vm.iter().map(|v| !v).collect();
    let to_world = distance_to(&world_mask, 4);
    let (edge, n_edge) = mean_diff(&moving.rgba, &steady.rgba, |i| vm[i] && to_world[i] == 1);
    let (inner, n_inner) = mean_diff(&moving.rgba, &steady.rgba, |i| vm[i] && to_world[i] > 4);
    eprintln!("at the wall, turning vs still: gun edge {edge:.2} ({n_edge} px), gun inside {inner:.3} ({n_inner} px)");
    assert!(n_edge > 300 && n_inner > 5000);
    assert!(edge < 2.5, "the gun's edge smears with the wall's motion: {edge:.2}");
    assert!(inner < 1.0, "the gun's inside changed while turning: {inner:.3}");
}
