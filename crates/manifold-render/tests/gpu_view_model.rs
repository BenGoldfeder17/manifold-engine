//! First-person view models (issue #22): an `INST_FLAG_VIEWMODEL` instance is drawn over a wall
//! the camera stands against, casts no shadow, is in no mirror, writes zero motion vectors when
//! the camera turns, and is drawn once even where a portal leads back into the camera's cell.
//! Every check has a control: the same mesh placed as ordinary world geometry does clip, cast a
//! shadow, show in the mirror and show again through the portal. Skips without a hardware GPU.
//!
//! Set `MANIFOLD_R1_OUT=<dir>` to also write the rendered PNGs.

use manifold_assets::{
    AssetRegistry, CoordSpace, INST_FLAG_VIEWMODEL, MeshAsset, MeshGpuFrame, MeshNode, MeshTilt, PartBuilder,
    starter::MeshPlacement,
};
use manifold_core::blueprint::LevelBlueprint;
use manifold_core::consts::{CEIL, EYE, WALL_T, mat};
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{EdgeKind, LevelMeta, Pose, World};
use manifold_render::{
    BackendPreference, DebugView, FrameScene, GBufferReadback, GpuContext, RayQuality, RenderConfig, Renderer,
    UpscaleMode, create_headless_context, trace_primary_with_meshes,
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

fn level(walls: &str, sky: bool) -> World {
    let sky_table = if sky {
        "[sky]\nenabled = true\nzenith_color = [0.1, 0.24, 0.58]\nhorizon_color = [0.55, 0.7, 0.88]\nsun_dir = [0.0, -0.5, 0.85]\nsun_color = [1.0, 0.96, 0.88]\nsun_intensity = 2.6\n"
    } else {
        ""
    };
    let toml = format!(
        "name = \"view model\"\ngeometry_mode = \"euclidean\"\nfog_density = 0.0\n{sky_table}[spawn]\nroom = \"r\"\nx = 0.5\ny = 0.5\n\
         [[rooms]]\nid = \"r\"\nwidth = 3\ndepth = 3\nfloor_mat = \"white_tile\"\nwall_mat = \"{walls}\"\nopen_sky = {sky}\n{}",
        if sky { "light_every = 0\n" } else { "" }
    );
    LevelBlueprint::from_toml_str(&toml).and_then(|b| b.compile()).expect("test world")
}

/// One cell whose east wall is a portal into its own south wall: looking east you see the cell
/// again, turned by 90 degrees.
fn loop_world() -> World {
    let mut b = manifold_core::WorldBuilder::new();
    let room = b.euclidean_room(1, 1, 0.0, CEIL, mat::WHITE_TILE, mat::PLASTER, mat::CEIL_TILE, false, 0);
    let c = room.at(0, 0);
    b.link_ex(c, 0, c, 3, EdgeKind::Open, false, 0.0);
    b.finish(LevelMeta::default())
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

/// A gun: a long body along +x, a sight on top and a box on its left side.
fn registry() -> AssetRegistry {
    let mut reg = AssetRegistry::builtin_starter();
    let mut pb = PartBuilder::new(0);
    pb.add_box([-0.1, -0.04, 0.0], [0.6, 0.04, 0.08], [0.25, 0.25, 0.28, 1.0], 0.4, 0.0);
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

/// The gun held by `camera` (forward 0.25, right 0.1, down 0.1), as a view model or, for the
/// controls, as ordinary world geometry at the same place.
fn placement(world: &World, camera: &Camera, view_model: bool) -> MeshPlacement<'static> {
    let (f, r, u) = camera.basis();
    let p = [0, 1, 2].map(|k| camera.pos[k] + f[k] * 0.25 + r[k] * 0.1 - u[k] * 0.1);
    let pose = Pose { cell: camera.cell, x: p[0], y: p[1], yaw: camera.yaw, mirror: camera.mirror };
    let z = if view_model { p[2] } else { p[2] - world.cell(camera.cell).floor.at(p[0], p[1]) };
    MeshPlacement {
        mesh_id: "gun",
        pose,
        z_offset: z,
        tilt: MeshTilt::new(camera.pitch, camera.roll),
        view_model,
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

fn renderer(ctx: &GpuContext, world: &World, quality: RayQuality) -> Renderer {
    let cfg = RenderConfig {
        quality,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (W, H),
        debug_view: DebugView::None,
        ..RenderConfig::default()
    };
    let mut r = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(world, &LightBake::flat(world.len(), 0.5)));
    r
}

fn camera(cell: u32, pos: [f32; 3], yaw: f32, pitch: f32) -> Camera {
    Camera { cell, pos, yaw, pitch, fov_y: 60.0_f32.to_radians(), ..Camera::default() }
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
}

impl Shot {
    /// Pixels showing a view-model instance, as (pixel, triangle relative to the instance).
    fn view_model_px(&self) -> Vec<(usize, u32)> {
        (0..self.g.samples.len())
            .filter_map(|i| {
                let (inst, tri) = self.g.samples[i].mesh_hit()?;
                (self.g.instances[inst as usize].meta[2] & INST_FLAG_VIEWMODEL != 0).then_some((i, tri))
            })
            .collect()
    }

    /// Mesh pixels of any kind.
    fn mesh_mask(&self) -> Vec<bool> {
        self.g.samples.iter().map(|s| s.mesh_hit().is_some()).collect()
    }
}

fn shoot(
    ctx: &GpuContext,
    r: &mut Renderer,
    world: &World,
    cam: Camera,
    frame: Option<&MeshGpuFrame>,
    name: &str,
) -> Shot {
    let rgba = r.render_to_rgba8(&ctx.device, &ctx.queue, &frame_scene(world, cam, frame, true)).0;
    save(&format!("{name}.png"), &rgba);
    Shot { rgba, g: r.read_gbuffer(&ctx.device, &ctx.queue).unwrap() }
}

/// Pixels outside `mask` (grown by 3 px, to leave out the denoiser's edge blending) whose
/// brightness differs by more than 40 between two images.
fn changed_outside(a: &[u8], b: &[u8], mask: &[bool]) -> usize {
    let near_mask = |i: usize| {
        let (x, y) = ((i as u32 % W) as i32, (i as u32 / W) as i32);
        (-3..=3).any(|dy| {
            (-3..=3).any(|dx| {
                let (nx, ny) = (x + dx, y + dy);
                nx >= 0 && ny >= 0 && nx < W as i32 && ny < H as i32 && mask[(ny as u32 * W + nx as u32) as usize]
            })
        })
    };
    let lum = |img: &[u8], i: usize| img[i * 4] as i32 + img[i * 4 + 1] as i32 + img[i * 4 + 2] as i32;
    let changed: Vec<bool> =
        (0..(W * H) as usize).map(|i| (lum(a, i) - lum(b, i)).abs() > 40 && !near_mask(i)).collect();
    // Diff image for the eye: changed pixels red, the mask grey.
    let mut diff = vec![0u8; (W * H * 4) as usize];
    for i in 0..(W * H) as usize {
        let c = if changed[i] {
            [255, 0, 0]
        } else if mask[i] {
            [90, 90, 90]
        } else {
            [0, 0, 0]
        };
        diff[i * 4..i * 4 + 4].copy_from_slice(&[c[0], c[1], c[2], 255]);
    }
    save(&format!("diff_{}.png", DIFF_N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)), &diff);
    changed.iter().filter(|&&c| c).count()
}

static DIFF_N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// GPU G-buffer against the CPU reference tracer (view-model test included).
fn cpu_agreement(world: &World, frame: &MeshGpuFrame, cam: &Camera, shot: &Shot) -> f64 {
    let aspect = W as f32 / H as f32;
    let mut agree = 0usize;
    for py in 0..H {
        let ny = 1.0 - ((py as f32 + 0.5) / H as f32) * 2.0;
        for px in 0..W {
            let nx = ((px as f32 + 0.5) / W as f32) * 2.0 - 1.0;
            let s = shot.g.at(px, py);
            let cpu =
                trace_primary_with_meshes::<&[u8]>(world, frame, &[], cam.cell, cam.pos, cam.ray(nx, ny, aspect), 60.0);
            let gpu_tri = s.mesh_hit().map(|(i, t)| shot.g.instances[i as usize].meta[3] + t);
            if cpu.surf == s.surf
                && gpu_tri == cpu.mesh.map(|m| m.tri_idx)
                && (cpu.surf == 0 || (cpu.t - s.t).abs() < 0.01)
            {
                agree += 1;
            }
        }
    }
    agree as f64 / (W * H) as f64
}

#[test]
fn view_model_is_drawn_whole_with_the_camera_against_a_wall() {
    let Some(ctx) = gpu() else { return };
    let world = level("plaster", false);
    let reg = registry();
    let mut r = renderer(&ctx, &world, RayQuality::High);
    let open = camera(cell_at(&world, 1, 1), [0.5, 0.5, EYE], NORTH, -0.05);
    // 5 cm (0.025 cells) from the north wall's face.
    let wall = camera(cell_at(&world, 1, 2), [0.5, 1.0 - WALL_T - 0.025, EYE], NORTH, -0.05);
    let open_frame = reg.build_gpu_frame(&world, &[placement(&world, &open, true)]);
    let wall_frame = reg.build_gpu_frame(&world, &[placement(&world, &wall, true)]);
    let a = shoot(&ctx, &mut r, &world, open, Some(&open_frame), "vm_open_room");
    let b = shoot(&ctx, &mut r, &world, wall, Some(&wall_frame), "vm_at_wall");
    let (pa, pb) = (a.view_model_px(), b.view_model_px());
    eprintln!("view-model pixels: open room {}, at the wall {}", pa.len(), pb.len());
    assert!(pa.len() > 1500, "the view model is too small to test ({} px)", pa.len());
    assert_eq!(pa, pb, "the view model's pixels differ between the open room and the wall");
    // Control: the same mesh as world geometry is cut off by the wall.
    let world_frame = reg.build_gpu_frame(&world, &[placement(&world, &wall, false)]);
    let c = shoot(&ctx, &mut r, &world, wall, Some(&world_frame), "world_gun_at_wall");
    let clipped = c.mesh_mask().iter().filter(|&&m| m).count();
    assert!(clipped * 2 < pa.len(), "control: a world mesh at the wall should be clipped ({clipped} px)");
    let agree = cpu_agreement(&world, &wall_frame, &wall, &b);
    eprintln!("CPU/GPU agreement at the wall: {:.3}%", agree * 100.0);
    assert!(agree >= 0.998);
}

#[test]
fn view_model_casts_no_shadow() {
    let Some(ctx) = gpu() else { return };
    let world = level("plaster", true);
    let reg = registry();
    let cam = camera(cell_at(&world, 1, 1), [0.5, 0.3, EYE], NORTH, -0.6);
    let bare = shoot(&ctx, &mut renderer(&ctx, &world, RayQuality::High), &world, cam, None, "shadow_bare");
    let vm_frame = reg.build_gpu_frame(&world, &[placement(&world, &cam, true)]);
    let vm =
        shoot(&ctx, &mut renderer(&ctx, &world, RayQuality::High), &world, cam, Some(&vm_frame), "shadow_view_model");
    let world_frame = reg.build_gpu_frame(&world, &[placement(&world, &cam, false)]);
    let ctl =
        shoot(&ctx, &mut renderer(&ctx, &world, RayQuality::High), &world, cam, Some(&world_frame), "shadow_world_gun");
    let vm_changed = changed_outside(&vm.rgba, &bare.rgba, &vm.mesh_mask());
    let ctl_changed = changed_outside(&ctl.rgba, &bare.rgba, &ctl.mesh_mask());
    eprintln!("pixels changed outside the gun: view model {vm_changed}, world mesh {ctl_changed}");
    assert!(vm.view_model_px().len() > 1500);
    assert!(ctl_changed > 300, "control: the world mesh should cast a visible shadow ({ctl_changed} px)");
    assert!(vm_changed < 20, "the view model changed {vm_changed} pixels outside itself (a shadow?)");
}

#[test]
fn view_model_is_not_in_a_mirror() {
    let Some(ctx) = gpu() else { return };
    let world = level("mirror", false);
    let reg = registry();
    // 0.8 cells from the north mirror wall.
    let cam = camera(cell_at(&world, 1, 2), [0.5, 1.0 - WALL_T - 0.8, EYE], NORTH, -0.08);
    let bare = shoot(&ctx, &mut renderer(&ctx, &world, RayQuality::High), &world, cam, None, "mirror_bare");
    let vm_frame = reg.build_gpu_frame(&world, &[placement(&world, &cam, true)]);
    let vm =
        shoot(&ctx, &mut renderer(&ctx, &world, RayQuality::High), &world, cam, Some(&vm_frame), "mirror_view_model");
    let world_frame = reg.build_gpu_frame(&world, &[placement(&world, &cam, false)]);
    let ctl =
        shoot(&ctx, &mut renderer(&ctx, &world, RayQuality::High), &world, cam, Some(&world_frame), "mirror_world_gun");
    let vm_changed = changed_outside(&vm.rgba, &bare.rgba, &vm.mesh_mask());
    let ctl_changed = changed_outside(&ctl.rgba, &bare.rgba, &ctl.mesh_mask());
    eprintln!("pixels changed outside the gun: view model {vm_changed}, world mesh {ctl_changed}");
    assert!(vm.view_model_px().len() > 1500);
    assert!(ctl_changed > 200, "control: the world mesh should show in the mirror ({ctl_changed} px)");
    assert!(vm_changed < 20, "the view model changed {vm_changed} pixels outside itself (a reflection?)");
}

#[test]
fn view_model_has_zero_motion_vectors_when_the_camera_turns() {
    let Some(ctx) = gpu() else { return };
    let world = level("plaster", false);
    let reg = registry();
    let mut r = renderer(&ctx, &world, RayQuality::High);
    let cell = cell_at(&world, 1, 1);
    let mut last = None;
    for (k, yaw) in [NORTH, NORTH + 0.06].into_iter().enumerate() {
        let cam = camera(cell, [0.5, 0.5, EYE], yaw, -0.05 - 0.02 * k as f32);
        let frame = reg.build_gpu_frame(&world, &[placement(&world, &cam, true)]);
        let rgba = r.render_to_rgba8(&ctx.device, &ctx.queue, &frame_scene(&world, cam, Some(&frame), false)).0;
        save(&format!("motion_{k}.png"), &rgba);
        last = Some(Shot { rgba, g: r.read_gbuffer(&ctx.device, &ctx.queue).unwrap() });
    }
    let shot = last.unwrap();
    let vm: Vec<usize> = shot.view_model_px().into_iter().map(|(i, _)| i).collect();
    assert!(vm.len() > 1500);
    // The G-buffer marks them (motion -16, outside the valid range); the upscaler gets zero.
    let unmarked = vm.iter().filter(|&&i| shot.g.samples[i].motion != [-16.0, -16.0]).count();
    assert_eq!(unmarked, 0, "{unmarked} of {} view-model pixels are not marked in the G-buffer", vm.len());
    let resolved = r.read_resolved(&ctx.device, &ctx.queue).unwrap();
    let moving = vm.iter().filter(|&&i| resolved.motion[i] != [0.0, 0.0]).count();
    assert_eq!(moving, 0, "{moving} of {} view-model pixels have motion vectors", vm.len());
    // The world behind it does move.
    let walls: Vec<f32> = shot.g.samples.iter().filter(|s| s.surf == 4).map(|s| s.motion[0].abs()).collect();
    let mean = walls.iter().sum::<f32>() / walls.len().max(1) as f32;
    assert!(walls.len() > 1000 && mean > 0.01, "control: walls should move ({} px, mean |mv.x| {mean})", walls.len());
}

#[test]
fn view_model_is_drawn_once_where_a_portal_leads_back_into_the_camera_cell() {
    let Some(ctx) = gpu() else { return };
    let world = loop_world();
    let reg = registry();
    let mut r = renderer(&ctx, &world, RayQuality::High);
    let cam = camera(world.meta.spawn.cell, [0.3, 0.75, 0.6], 0.0, -0.15);
    // Control: as world geometry the gun shows again through the portal loop.
    let world_frame = reg.build_gpu_frame(&world, &[placement(&world, &cam, false)]);
    let ctl = shoot(&ctx, &mut r, &world, cam, Some(&world_frame), "loop_world_gun");
    let again = ctl.g.samples.iter().filter(|s| s.mesh_hit().is_some() && s.portal_steps > 0).count();
    assert!(again > 50, "control: the loop should show the world mesh again ({again} px)");

    let vm_frame = reg.build_gpu_frame(&world, &[placement(&world, &cam, true)]);
    let vm = shoot(&ctx, &mut r, &world, cam, Some(&vm_frame), "loop_view_model");
    let px = vm.view_model_px();
    let through_portal = px.iter().filter(|&&(i, _)| vm.g.samples[i].portal_steps > 0).count();
    assert!(px.len() > 1500);
    assert_eq!(through_portal, 0, "the view model is drawn again through the portal");
    // Exactly the pixels it covers in an ordinary room with the same camera.
    let room = level("plaster", false);
    let mut r2 = renderer(&ctx, &room, RayQuality::High);
    let room_cam = Camera { cell: cell_at(&room, 1, 1), ..cam };
    let room_frame = reg.build_gpu_frame(&room, &[placement(&room, &room_cam, true)]);
    let plain = shoot(&ctx, &mut r2, &room, room_cam, Some(&room_frame), "loop_reference_room");
    assert_eq!(px, plain.view_model_px());
    let agree = cpu_agreement(&world, &vm_frame, &cam, &vm);
    eprintln!("CPU/GPU agreement in the loop: {:.3}%", agree * 100.0);
    assert!(agree >= 0.998);
}
