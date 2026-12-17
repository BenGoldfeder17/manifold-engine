//! A view model under open sky is lit by the sun (unshadowed), like the same mesh placed as world
//! geometry; nothing else rendered at quality `Off` gets that term, and a view model in a roofed
//! cell of a sky level does not get it either. Skips without a hardware GPU.
//!
//! Set `MANIFOLD_VM_SUN_OUT=<dir>` to also write the rendered PNGs.

use manifold_assets::{
    AssetRegistry, CoordSpace, INST_FLAG_VIEWMODEL, MeshAsset, MeshGpuFrame, MeshNode, MeshTilt, PartBuilder,
    starter::MeshPlacement,
};
use manifold_core::blueprint::LevelBlueprint;
use manifold_core::consts::EYE;
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{Pose, World};
use manifold_render::{
    BackendPreference, DebugView, FrameScene, GBufferReadback, GpuContext, RayQuality, RenderConfig, Renderer,
    UpscaleMode, create_headless_context,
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

/// A 3x3 room in a level with the sky and sun on; `open_sky` says whether the room itself is
/// open to it (no ceiling lights either way).
fn level(open_sky: bool) -> World {
    let toml = format!(
        "name = \"view model sun\"\ngeometry_mode = \"euclidean\"\nfog_density = 0.0\n\
         [sky]\nenabled = true\nzenith_color = [0.1, 0.24, 0.58]\nhorizon_color = [0.55, 0.7, 0.88]\nsun_dir = [0.0, -0.5, 0.85]\nsun_color = [1.0, 0.96, 0.88]\nsun_intensity = 2.6\n\
         [spawn]\nroom = \"r\"\nx = 0.5\ny = 0.5\n\
         [[rooms]]\nid = \"r\"\nwidth = 3\ndepth = 3\nfloor_mat = \"white_tile\"\nwall_mat = \"plaster\"\nopen_sky = {open_sky}\nlight_every = 0\n"
    );
    LevelBlueprint::from_toml_str(&toml).and_then(|b| b.compile()).expect("test world")
}

fn centre_cell(world: &World) -> u32 {
    let c = world.meta.spawn.cell;
    world.cell(world.cell(c).edges[1].to).edges[0].to
}

/// A gun: a long body along +x, a sight on top and a box on its left side.
fn registry() -> AssetRegistry {
    let mut reg = AssetRegistry::builtin_starter();
    let mut pb = PartBuilder::new(0);
    pb.add_box([-0.1, -0.04, 0.0], [0.6, 0.04, 0.08], [0.55, 0.55, 0.58, 1.0], 0.6, 0.0);
    pb.add_box([0.05, -0.015, 0.08], [0.15, 0.015, 0.1], [0.9, 0.5, 0.1, 1.0], 0.6, 0.0);
    pb.add_box([0.1, 0.04, 0.02], [0.3, 0.08, 0.06], [0.1, 0.6, 0.9, 1.0], 0.6, 0.0);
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

/// The gun held by `camera`, as a view model or, for the controls, as world geometry there.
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

fn frame_scene<'a>(world: &'a World, camera: Camera, meshes: Option<&'a MeshGpuFrame>) -> FrameScene<'a> {
    FrameScene {
        world: Some(world),
        camera,
        meshes,
        sky: world.meta.sky,
        fog_density: 0.0,
        reset_history: true,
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

fn save(name: &str, img: &[u8]) {
    let Some(dir) = std::env::var_os("MANIFOLD_VM_SUN_OUT") else { return };
    let dir = std::path::PathBuf::from(dir);
    std::fs::create_dir_all(&dir).unwrap();
    let img = manifold_assets::AtlasImage { width: W, height: H, rgba: img.to_vec() };
    std::fs::write(dir.join(name), img.encode_png().unwrap()).unwrap();
}

struct Shot {
    rgba: Vec<u8>,
    g: GBufferReadback,
}

/// Render `world` from `cam` with the gun held as a view model or placed as world geometry.
fn shoot(
    ctx: &GpuContext,
    world: &World,
    reg: &AssetRegistry,
    quality: RayQuality,
    cam: Camera,
    view_model: bool,
    name: &str,
) -> Shot {
    let frame = reg.build_gpu_frame(world, &[placement(world, &cam, view_model)]);
    let mut r = renderer(ctx, world, quality);
    let rgba = r.render_to_rgba8(&ctx.device, &ctx.queue, &frame_scene(world, cam, Some(&frame))).0;
    save(&format!("{name}.png"), &rgba);
    Shot { rgba, g: r.read_gbuffer(&ctx.device, &ctx.queue).unwrap() }
}

/// Pixels showing the gun whose four neighbours show it too (away from the denoiser's edge
/// blending), with whether they are view-model pixels.
fn gun_interior(s: &Shot) -> Vec<(usize, bool)> {
    let hit = |x: i32, y: i32| -> Option<bool> {
        if x < 0 || y < 0 || x >= W as i32 || y >= H as i32 {
            return None;
        }
        let (inst, _) = s.g.at(x as u32, y as u32).mesh_hit()?;
        Some(s.g.instances[inst as usize].meta[2] & INST_FLAG_VIEWMODEL != 0)
    };
    let mut out = Vec::new();
    for y in 0..H as i32 {
        for x in 0..W as i32 {
            if let Some(vm) = hit(x, y)
                && [(1, 0), (-1, 0), (0, 1), (0, -1)].iter().all(|(dx, dy)| hit(x + dx, y + dy).is_some())
            {
                out.push(((y as u32 * W + x as u32) as usize, vm));
            }
        }
    }
    out
}

/// Mean brightness (r + g + b) over `px` in `img`.
fn mean_lum(img: &[u8], px: &[usize]) -> f64 {
    let sum: u64 = px.iter().map(|&i| img[i * 4] as u64 + img[i * 4 + 1] as u64 + img[i * 4 + 2] as u64).sum();
    sum as f64 / px.len().max(1) as f64
}

/// The gun's interior pixels in both shots (the view model's and the world gun's).
fn common_gun_px(vm: &Shot, world: &Shot) -> Vec<usize> {
    let a = gun_interior(vm);
    assert!(a.iter().all(|&(_, is_vm)| is_vm), "the view-model shot must show only the view model");
    let b: std::collections::BTreeSet<usize> = gun_interior(world)
        .into_iter()
        .map(|(i, is_vm)| {
            assert!(!is_vm, "the control shot must show a world mesh");
            i
        })
        .collect();
    a.into_iter().map(|(i, _)| i).filter(|i| b.contains(i)).collect()
}

fn camera(world: &World) -> Camera {
    Camera {
        cell: centre_cell(world),
        pos: [0.5, 0.3, EYE],
        yaw: NORTH,
        pitch: -0.6,
        fov_y: 60.0_f32.to_radians(),
        ..Camera::default()
    }
}

#[test]
fn view_model_under_open_sky_is_sunlit_like_world_geometry() {
    let Some(ctx) = gpu() else { return };
    let world = level(true);
    let reg = registry();
    let cam = camera(&world);
    let vm = shoot(&ctx, &world, &reg, RayQuality::High, cam, true, "sun_vm_high");
    let ctl = shoot(&ctx, &world, &reg, RayQuality::High, cam, false, "sun_world_gun_high");
    let px = common_gun_px(&vm, &ctl);
    let (l_vm, l_ctl) = (mean_lum(&vm.rgba, &px), mean_lum(&ctl.rgba, &px));
    eprintln!("open sky, High: {} gun px, view model {l_vm:.1}, world gun {l_ctl:.1}", px.len());
    assert!(px.len() > 1000, "the gun is too small to test ({} px)", px.len());
    // The world gun also gets reflection rays (its glossy sides mirror the bright floor and sky),
    // which a view model never casts, so it stays somewhat brighter; without the sun term the view
    // model was at about a sixth of it.
    assert!(l_vm >= 0.7 * l_ctl, "the view model ({l_vm:.1}) is much darker than the sunlit world gun ({l_ctl:.1})");
    assert!(l_vm <= 1.25 * l_ctl, "the view model ({l_vm:.1}) is much brighter than the sunlit world gun ({l_ctl:.1})");
}

#[test]
fn only_view_models_get_the_sun_at_quality_off() {
    let Some(ctx) = gpu() else { return };
    let world = level(true);
    let reg = registry();
    let cam = camera(&world);
    let vm = shoot(&ctx, &world, &reg, RayQuality::Off, cam, true, "sun_vm_off");
    let ctl = shoot(&ctx, &world, &reg, RayQuality::Off, cam, false, "sun_world_gun_off");
    let px = common_gun_px(&vm, &ctl);
    let (l_vm, l_ctl) = (mean_lum(&vm.rgba, &px), mean_lum(&ctl.rgba, &px));
    eprintln!("open sky, Off: {} gun px, view model {l_vm:.1}, world gun {l_ctl:.1}", px.len());
    assert!(px.len() > 1000);
    // A world mesh at quality Off has no sun term (no secondary rays); the view model does.
    assert!(
        l_vm >= 1.3 * l_ctl,
        "the view model ({l_vm:.1}) should be sunlit next to the unlit world gun ({l_ctl:.1})"
    );
}

#[test]
fn view_model_in_a_roofed_cell_gets_no_sun() {
    let Some(ctx) = gpu() else { return };
    let world = level(false);
    let reg = registry();
    let cam = camera(&world);
    let vm = shoot(&ctx, &world, &reg, RayQuality::High, cam, true, "roof_vm_high");
    let ctl = shoot(&ctx, &world, &reg, RayQuality::High, cam, false, "roof_world_gun_high");
    let px = common_gun_px(&vm, &ctl);
    let (l_vm, l_ctl) = (mean_lum(&vm.rgba, &px), mean_lum(&ctl.rgba, &px));
    eprintln!("roofed, High: {} gun px, view model {l_vm:.1}, world gun {l_ctl:.1}", px.len());
    assert!(px.len() > 1000);
    assert!(
        l_vm <= 1.25 * l_ctl + 6.0,
        "the view model ({l_vm:.1}) is lit by a sun the roof hides from the world gun ({l_ctl:.1})"
    );
}
