//! The built-in third-person view on the GPU (issue #38): the player's own body is drawn in front
//! of the camera, also up close against a wall and through a portal, never through the wall
//! behind, and whole where it reaches over a cell edge. Counts surface ids and cells of the
//! G-buffer only (no colours, no adapter limits). Skips without a hardware GPU.
//!
//! Set `MANIFOLD_ISSUE38B_OUT=<dir>` to also write the rendered PNGs.

use manifold_assets::{AssetRegistry, AtlasImage};
use manifold_core::builder::{Patch, WorldBuilder};
use manifold_core::consts::mat;
use manifold_core::view::{PostProfile, SpriteInst, sprite_kind};
use manifold_core::world::{CellId, EdgeKind, LevelMeta, Pose, World};
use manifold_gameplay::{GameSession, PlayerInput, ViewMode};
use manifold_render::{
    BackendPreference, FrameScene, GBufferReadback, GpuContext, RenderConfig, Renderer, UpscaleMode,
    create_headless_context,
};

const SURF_MISS: u32 = 0;
const SURF_SPRITE: u32 = 10; // march.wgsl
const W: u32 = 160;
const H: u32 = 120;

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
    b.euclidean_room(w, h, 0.0, 2.0, mat::CONCRETE, mat::BRICK, mat::CEIL_TILE, false, 1)
}

/// Two 3x3 rooms: A's `at(0,1)` west edge glued to B by a rotated open portal or a closed door.
fn two_rooms(rotated: bool) -> (World, Patch, Patch) {
    let mut b = WorldBuilder::new();
    let a = room(&mut b, 3, 3);
    let bp = room(&mut b, 3, 3);
    if rotated {
        b.link(a.at(0, 1), 2, bp.at(1, 2), 1, EdgeKind::Open);
    } else {
        b.link(a.at(0, 1), 2, bp.at(2, 1), 0, EdgeKind::Wall);
    }
    let spawn = Pose::new(a.at(1, 1), 0.5, 0.5, 0.0);
    (b.finish(LevelMeta { spawn, ..LevelMeta::default() }), a, bp)
}

fn one_room(w: u32, h: u32) -> (World, Patch) {
    let mut b = WorldBuilder::new();
    let r = room(&mut b, w, h);
    let spawn = Pose::new(r.at(w / 2, h / 2), 0.5, 0.5, 0.0);
    (b.finish(LevelMeta { spawn, ..LevelMeta::default() }), r)
}

/// A session with player 0 standing at `pose`, at rest.
fn session_at(world: World, pose: Pose) -> GameSession {
    let mut s = GameSession::new(world, AssetRegistry::builtin_starter(), PostProfile::CleanModern);
    s.player.pose = pose;
    s.player.phys.z = s.world.cell(pose.cell).floor.at(pose.x, pose.y);
    s.player.phys.vel = [0.0; 3];
    s.player.phys.grounded = true;
    s
}

/// Player 0 in third person, snapped fully out, one idle step.
fn third_person(s: &mut GameSession) {
    assert!(s.set_view_mode(0, ViewMode::ThirdPerson));
    s.player.snap_view();
    let pose = s.player.pose;
    s.step(&PlayerInput::default(), 1.0 / 60.0);
    assert_eq!(s.player.pose, pose, "the player did not move");
}

/// Render view 0 of `s` with `sprites` and read its G-buffer.
fn shoot(ctx: &GpuContext, s: &GameSession, sprites: &[SpriteInst], name: &str) -> GBufferReadback {
    shoot_sized(ctx, s, sprites, name, (W, H))
}

/// [`shoot`] at `size`.
fn shoot_sized(
    ctx: &GpuContext,
    s: &GameSession,
    sprites: &[SpriteInst],
    name: &str,
    size: (u32, u32),
) -> GBufferReadback {
    let cfg = RenderConfig { upscale_mode: UpscaleMode::Bilinear, output_size: size, ..RenderConfig::default() };
    let mut r = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &s.gpu_cells);
    r.upload_vfx_atlases(&ctx.device, &ctx.queue, &s.assets);
    let meshes = s.build_visual_entities_for_view(0).0;
    let scene = FrameScene {
        world: Some(&s.world),
        camera: s.view_camera(0),
        sprites,
        meshes: Some(&meshes),
        fog_density: 0.0,
        reset_history: true,
        view_player: 0,
        ..FrameScene::default()
    };
    let (rgba, w, h) = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
    if let Some(dir) = std::env::var_os("MANIFOLD_ISSUE38B_OUT") {
        let dir = std::path::PathBuf::from(dir);
        std::fs::create_dir_all(&dir).unwrap();
        let img = AtlasImage { width: w, height: h, rgba };
        std::fs::write(dir.join(format!("{name}.png")), img.encode_png().unwrap()).unwrap();
    }
    r.read_gbuffer(&ctx.device, &ctx.queue).expect("G-buffer")
}

fn view0(ctx: &GpuContext, s: &GameSession, name: &str) -> GBufferReadback {
    let sprites = s.build_visual_entities_for_view(0).1;
    shoot(ctx, s, &sprites, name)
}

fn sprite_share(g: &GBufferReadback) -> f32 {
    g.samples.iter().filter(|p| p.surf == SURF_SPRITE).count() as f32 / g.samples.len() as f32
}

fn sprite_cells(g: &GBufferReadback, cell: CellId) -> usize {
    g.samples.iter().filter(|p| p.surf == SURF_SPRITE && p.cell == cell).count()
}

#[test]
fn third_person_shows_the_players_body() {
    let Some(ctx) = gpu() else { return };
    let (w, r) = one_room(5, 5);
    let mut s = session_at(w, Pose::new(r.at(2, 2), 0.5, 0.5, 0.0));
    s.step(&PlayerInput::default(), 1.0 / 60.0);
    let g = view0(&ctx, &s, "38b_first_person");
    assert_eq!(sprite_share(&g), 0.0, "first person: the own body is not seen");
    third_person(&mut s);
    let g = view0(&ctx, &s, "38b_third_person");
    let share = sprite_share(&g);
    eprintln!("third person: {:.2} % sprite samples", share * 100.0);
    assert!(share > 0.01, "third person: the body is seen ({:.3} %)", share * 100.0);
}

#[test]
fn a_wall_behind_is_never_seen_through() {
    let Some(ctx) = gpu() else { return };
    let (w, a, bp) = two_rooms(false);
    // 0.25 in front of the closed door: the camera is pulled in to about 0.11 behind the pivot.
    // (The body is then about 70 degrees left of the view axis, outside the view.)
    let mut s = session_at(w.clone(), Pose::new(a.at(0, 1), 0.25, 0.5, 0.0));
    third_person(&mut s);
    let fc = s.player.third_person_camera(&s.world).expect("camera");
    assert!(a.contains(s.view_camera(0).cell), "{fc:?}");
    assert!(fc.boom < 0.15, "pulled in by the closed door: {}", fc.boom);
    let g = view0(&ctx, &s, "38b_closed_door");
    let through = g.samples.iter().filter(|p| p.surf != SURF_MISS && bp.contains(p.cell)).count();
    assert_eq!(through, 0, "samples of room B seen through the closed door");

    // 0.6 in front of it: the camera is pulled in so far (boom about 0.46, the body about 0.55
    // from the camera, in the view's lower left) that today's own-body rule (owner 0,
    // `near_skip` 0.65) would hide the body; it is drawn.
    let mut s = session_at(w, Pose::new(a.at(0, 1), 0.6, 0.5, 0.0));
    third_person(&mut s);
    let fc = s.player.third_person_camera(&s.world).expect("camera");
    assert!(a.contains(fc.camera.cell) && fc.boom < 0.5, "pulled in: {fc:?}");
    let sprites = s.build_visual_entities_for_view(0).1;
    let g = shoot(&ctx, &s, &sprites, "38b_closed_door_near");
    let through = g.samples.iter().filter(|p| p.surf != SURF_MISS && bp.contains(p.cell)).count();
    assert_eq!(through, 0, "samples of room B seen through the closed door");
    let share = sprite_share(&g);
    let today: Vec<SpriteInst> =
        sprites
            .iter()
            .map(|sp| {
                if sp.kind == sprite_kind::PLAYER_BODY { SpriteInst { owner: 0, near_skip: 0.65, ..*sp } } else { *sp }
            })
            .collect();
    let hidden = sprite_share(&shoot(&ctx, &s, &today, "38b_closed_door_near_today"));
    eprintln!(
        "closed door 0.6 behind: {:.2} % sprite samples ({:.2} % with today's rule)",
        share * 100.0,
        hidden * 100.0
    );
    assert!(share > 0.01, "the body is drawn with the camera pulled in ({:.3} %)", share * 100.0);
    assert!(hidden < share / 4.0, "today's rule would hide most of it ({hidden} vs {share})");
}

#[test]
fn the_camera_behind_a_portal_draws_the_player() {
    let Some(ctx) = gpu() else { return };
    let (w, a, bp) = two_rooms(true);
    let mut s = session_at(w, Pose::new(a.at(0, 1), 0.4, 0.5, 0.0));
    third_person(&mut s);
    assert!(bp.contains(s.view_camera(0).cell), "the camera is behind the portal: {:?}", s.view_camera(0));
    let g = view0(&ctx, &s, "38b_portal");
    let share = sprite_share(&g);
    eprintln!("portal behind: {:.2} % sprite samples", share * 100.0);
    assert!(share > 0.01, "the body is seen through the portal ({:.3} %)", share * 100.0);
}

#[test]
fn the_body_is_whole_beside_a_cell_edge() {
    let Some(ctx) = gpu() else { return };
    let (w, r) = one_room(3, 3);
    // 0.05 from the edge: the opaque middle of the body texture reaches over it (the billboard is
    // 0.4 wide, the figure narrower).
    let mut s = session_at(w, Pose::new(r.at(1, 1), 0.5, 0.05, 0.0));
    third_person(&mut s);
    let sprites = s.build_visual_entities_for_view(0).1;
    let g = shoot(&ctx, &s, &sprites, "38b_edge");
    let (own, south) = (sprite_cells(&g, r.at(1, 1)), sprite_cells(&g, r.at(1, 0)));
    eprintln!("body samples: {own} in its cell, {south} south of the edge");
    assert!(own > 0, "the body is drawn in its own cell");
    assert!(south > 0, "the part of the body south of the edge is drawn");

    // Without the copies the renderer cuts the body at the edge.
    let cut: Vec<SpriteInst> = sprites
        .iter()
        .copied()
        .filter(|sp| sp.kind != sprite_kind::PLAYER_BODY || sp.cell == s.player.pose.cell)
        .collect();
    assert_eq!(cut.len() + 1, sprites.len(), "exactly one copy");
    let g = shoot(&ctx, &s, &cut, "38b_edge_cut");
    assert!(sprite_cells(&g, r.at(1, 1)) > 0);
    assert_eq!(sprite_cells(&g, r.at(1, 0)), 0, "no body south of the edge without the copy");
}

#[test]
fn the_body_is_in_frame_with_a_wall_half_a_cell_behind() {
    let Some(ctx) = gpu() else { return };
    // An 8 x 1 corridor, the player facing north half a cell from the south wall (the distance of
    // the stock facility's spawn): the camera is pulled in to 0.36 behind the pivot.
    let mut b = WorldBuilder::new();
    let c = b.euclidean_room(8, 1, 0.0, 1.6, mat::CONCRETE, mat::BRICK, mat::CEIL_TILE, false, 1);
    let pose = Pose::new(c.at(3, 0), 0.5, 0.5, std::f32::consts::FRAC_PI_2);
    let mut s = session_at(b.finish(LevelMeta { spawn: pose, ..LevelMeta::default() }), pose);
    third_person(&mut s);
    let fc = s.player.third_person_camera(&s.world).expect("camera");
    assert!((fc.boom - 0.36).abs() <= 0.005, "{fc:?}");
    // 16:9, the field the framing rule's figures use.
    let sprites = s.build_visual_entities_for_view(0).1;
    let g = shoot_sized(&ctx, &s, &sprites, "38b_corridor_framed", (160, 90));
    let (w, h) = (g.width, g.height);
    let body: Vec<(u32, u32)> =
        (0..h).flat_map(|y| (0..w).map(move |x| (x, y))).filter(|&(x, y)| g.at(x, y).surf == SURF_SPRITE).collect();
    let upper = body.iter().filter(|&&(_, y)| y < h / 2).count();
    let right = body.iter().filter(|&&(x, _)| x >= w / 2).count();
    eprintln!("{w}x{h}: {} body samples, {upper} in the upper half, {right} in the right half", body.len());
    assert!(upper > 0, "the head and shoulders are in the upper half of the view");
    assert_eq!(right, 0, "the body stays left of the crosshair");
}
