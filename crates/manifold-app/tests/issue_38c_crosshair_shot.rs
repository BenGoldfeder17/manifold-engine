//! The third-person crosshair on the GPU (issue #38): the pixel at the screen centre shows the
//! point a shot from the eye goes to, in a straight corridor and through a quarter-turn portal.
//! Compares cells and positions of the G-buffer only (no colours, no adapter limits). Skips
//! without a hardware GPU.
//!
//! Set `MANIFOLD_ISSUE38C_OUT=<dir>` to also write the rendered PNGs.

use manifold_assets::{AssetRegistry, AtlasImage};
use manifold_core::builder::{Patch, WorldBuilder};
use manifold_core::consts::mat;
use manifold_core::march::{Hit, Surf, march};
use manifold_core::view::{Camera, PostProfile};
use manifold_core::world::{EdgeKind, LevelMeta, Pose, World};
use manifold_gameplay::{GameSession, PlayerInput, ViewMode};
use manifold_render::{
    BackendPreference, FrameScene, GBufferReadback, GpuContext, RenderConfig, Renderer, UpscaleMode,
    create_headless_context,
};

const W: u32 = 128;
const H: u32 = 96;

fn gpu() -> Option<GpuContext> {
    match create_headless_context(BackendPreference::Auto) {
        Ok(c) => Some(c),
        Err(e) => {
            manifold_render::test_support::gpu_unavailable("GPU test", &e);
            None
        }
    }
}

fn room(b: &mut WorldBuilder, w: u32, h: u32) -> Patch {
    b.euclidean_room(w, h, 0.0, 1.6, mat::CONCRETE, mat::BRICK, mat::CEIL_TILE, false, 1)
}

/// An 8 x 1 corridor; the player in `at(0,0)` facing east.
fn corridor() -> (World, Pose) {
    let mut b = WorldBuilder::new();
    let c = room(&mut b, 8, 1);
    let spawn = Pose::new(c.at(0, 0), 0.5, 0.5, 0.0);
    (b.finish(LevelMeta { spawn, ..LevelMeta::default() }), spawn)
}

/// A 4 x 1 corridor C1 whose east end leads into the south end of a 1 x 6 corridor C2 (a
/// quarter-turn portal ahead of the player in `C1.at(0,0)` facing east).
fn portal_corridor() -> (World, Pose) {
    let mut b = WorldBuilder::new();
    let c1 = room(&mut b, 4, 1);
    let c2 = room(&mut b, 1, 6);
    b.link(c1.at(3, 0), 0, c2.at(0, 0), 3, EdgeKind::Open);
    let spawn = Pose::new(c1.at(0, 0), 0.5, 0.5, 0.0);
    (b.finish(LevelMeta { spawn, ..LevelMeta::default() }), spawn)
}

/// Player 0 at `pose`, at rest, in third person (snapped fully out, one idle step).
fn third_person_session(world: World, pose: Pose) -> GameSession {
    let mut s = GameSession::new(world, AssetRegistry::builtin_starter(), PostProfile::CleanModern);
    s.player.pose = pose;
    s.player.phys.z = s.world.cell(pose.cell).floor.at(pose.x, pose.y);
    s.player.phys.vel = [0.0; 3];
    s.player.phys.grounded = true;
    assert!(s.set_view_mode(0, ViewMode::ThirdPerson));
    s.player.snap_view();
    s.step(&PlayerInput::default(), 1.0 / 60.0);
    assert_eq!(s.player.pose, pose, "the player did not move");
    assert!(s.third_person_active(0));
    s
}

/// Render view 0 of `s` (no jitter: bilinear upscale) and read its G-buffer.
fn render(ctx: &GpuContext, s: &GameSession, name: &str) -> GBufferReadback {
    let cfg = RenderConfig { upscale_mode: UpscaleMode::Bilinear, output_size: (W, H), ..RenderConfig::default() };
    let mut r = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &s.gpu_cells);
    r.upload_vfx_atlases(&ctx.device, &ctx.queue, &s.assets);
    let (meshes, sprites) = s.build_visual_entities_for_view(0);
    let scene = FrameScene {
        world: Some(&s.world),
        camera: s.view_camera(0),
        sprites: &sprites,
        meshes: Some(&meshes),
        fog_density: 0.0,
        reset_history: true,
        view_player: 0,
        ..FrameScene::default()
    };
    let (rgba, w, h) = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
    if let Some(dir) = std::env::var_os("MANIFOLD_ISSUE38C_OUT") {
        let dir = std::path::PathBuf::from(dir);
        std::fs::create_dir_all(&dir).unwrap();
        let img = AtlasImage { width: w, height: h, rgba };
        std::fs::write(dir.join(format!("{name}.png")), img.encode_png().unwrap()).unwrap();
    }
    let g = r.read_gbuffer(&ctx.device, &ctx.queue).expect("G-buffer");
    assert_eq!((g.width, g.height), (W, H), "traced at the output size");
    g
}

fn dist(a: [f32; 3], b: [f32; 3]) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

fn trace(world: &World, cam: &Camera, dir: [f32; 3]) -> Hit {
    let h = march(world, cam.cell, cam.pos, dir, 64.0, 256);
    assert!(h.surf != Surf::Miss, "a surface: {h:?}");
    h
}

#[test]
fn the_centre_pixel_is_where_shots_go() {
    let Some(ctx) = gpu() else { return };
    for (name, (world, spawn)) in [("38c_corridor", corridor()), ("38c_portal", portal_corridor())] {
        let s = third_person_session(world, spawn);
        let g = render(&ctx, &s, name);
        let view = s.view_camera(0);

        // (a) The GPU agrees with the CPU for pixel (64, 48), traced through its centre.
        let ndc = [64.5 / W as f32 * 2.0 - 1.0, 1.0 - 48.5 / H as f32 * 2.0];
        let pixel = trace(&s.world, &view, view.ray(ndc[0], ndc[1], W as f32 / H as f32));
        let gs = g.at(W / 2, H / 2);
        assert_eq!(gs.cell, pixel.cell, "{name}: centre pixel cell (GPU {gs:?}, CPU {pixel:?})");
        let d = dist(gs.pos, pixel.pos);
        assert!(d <= 0.02, "{name}: centre pixel position: GPU {:?} vs CPU {:?} ({d})", gs.pos, pixel.pos);

        // (b) The exact centre ray and the shot line from the eye meet the same point; the eye's
        // look line does not.
        let centre = trace(&s.world, &view, view.basis().0);
        let aim = s.aim_camera(0);
        let shot = trace(&s.world, &aim, aim.basis().0);
        assert_eq!(shot.cell, centre.cell, "{name}: shot vs crosshair cell ({shot:?} vs {centre:?})");
        let d = dist(shot.pos, centre.pos);
        assert!(d <= 0.01, "{name}: the shot lands {d} from the crosshair's point");
        let eye = s.player.camera(&s.world);
        let look = trace(&s.world, &eye, eye.basis().0);
        assert!(
            look.cell != centre.cell || dist(look.pos, centre.pos) > 0.15,
            "{name}: the look line lands near the crosshair's point too ({look:?})"
        );
        eprintln!(
            "{name}: centre pixel at {:?} in cell {}, crosshair point {:?}, look line {:?} ({:.3} apart)",
            gs.pos,
            gs.cell,
            centre.pos,
            look.pos,
            dist(look.pos, centre.pos)
        );
    }
}
