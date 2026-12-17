//! A player's mesh avatar on the GPU (issue #38): not drawn in the player's own first-person view,
//! drawn in its third-person view and in another player's view. Counts mesh samples of the
//! G-buffer only (no colours, no adapter limits). Skips without a hardware GPU.
//!
//! Set `MANIFOLD_ISSUE38E_OUT=<dir>` to also write the rendered PNGs.

use std::f32::consts::PI;

use manifold_assets::{
    AnimChannel, AnimationClip, AssetRegistry, AtlasImage, ChannelValues, CoordSpace, MeshAsset, MeshNode, PartBuilder,
};
use manifold_core::builder::{Patch, WorldBuilder};
use manifold_core::consts::mat;
use manifold_core::view::PostProfile;
use manifold_core::world::{LevelMeta, Pose, World};
use manifold_gameplay::{GameSession, PlayerAvatar, PlayerInput, ViewMode};
use manifold_render::{
    BackendPreference, FrameScene, GBufferReadback, GpuContext, RenderConfig, Renderer, UpscaleMode,
    create_headless_context,
};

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

fn one_room(w: u32, h: u32) -> (World, Patch) {
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(w, h, 0.0, 2.0, mat::CONCRETE, mat::BRICK, mat::CEIL_TILE, false, 1);
    let spawn = Pose::new(r.at(w / 2, h / 2), 0.5, 0.5, 0.0);
    (b.finish(LevelMeta { spawn, ..LevelMeta::default() }), r)
}

/// A figure about 0.9 cells tall (legs, torso, head on node 1) with "Idle" and "Armature|Walk"
/// clips.
fn figure() -> MeshAsset {
    let mut pb = PartBuilder::new(1);
    pb.add_box([-0.08, -0.12, 0.0], [0.08, 0.12, 0.45], [0.6, 0.6, 0.6, 1.0], 0.6, 0.0);
    pb.add_box([-0.1, -0.18, 0.45], [0.1, 0.18, 0.75], [0.2, 0.4, 0.8, 1.0], 0.6, 0.0);
    pb.add_box([-0.08, -0.08, 0.75], [0.08, 0.08, 0.9], [0.9, 0.7, 0.6, 1.0], 0.6, 0.0);
    let id = [0.0, 0.0, 0.0, 1.0];
    let nodes = vec![
        MeshNode::from_trs("root", None, [0.0; 3], id, [1.0; 3]),
        MeshNode::from_trs("body", Some(0), [0.0; 3], id, [1.0; 3]),
    ];
    let hold = |name: &str, t: [f32; 3]| {
        AnimationClip::named(
            name,
            1.0,
            vec![AnimChannel::linear(1, vec![0.0, 1.0], ChannelValues::Translation(vec![t, t]))],
        )
    };
    let clips = vec![hold("Idle", [0.0; 3]), hold("Armature|Walk", [0.02, 0.0, 0.0])];
    MeshAsset::finish_full(
        "figure",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        clips,
        vec![],
        0.9,
    )
}

/// Render view `view` of `s` and read its G-buffer.
fn shoot(ctx: &GpuContext, s: &GameSession, view: usize, name: &str) -> GBufferReadback {
    let cfg = RenderConfig { upscale_mode: UpscaleMode::Bilinear, output_size: (W, H), ..RenderConfig::default() };
    let mut r = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &s.gpu_cells);
    r.upload_vfx_atlases(&ctx.device, &ctx.queue, &s.assets);
    let (meshes, sprites) = s.build_visual_entities_for_view(view);
    let scene = FrameScene {
        world: Some(&s.world),
        camera: s.view_camera(view),
        sprites: &sprites,
        meshes: Some(&meshes),
        fog_density: 0.0,
        reset_history: true,
        view_player: view as u8,
        ..FrameScene::default()
    };
    let (rgba, w, h) = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
    if let Some(dir) = std::env::var_os("MANIFOLD_ISSUE38E_OUT") {
        let dir = std::path::PathBuf::from(dir);
        std::fs::create_dir_all(&dir).unwrap();
        let img = AtlasImage { width: w, height: h, rgba };
        std::fs::write(dir.join(format!("{name}.png")), img.encode_png().unwrap()).unwrap();
    }
    r.read_gbuffer(&ctx.device, &ctx.queue).expect("G-buffer")
}

fn mesh_share(g: &GBufferReadback) -> f32 {
    g.samples.iter().filter(|p| p.mesh_hit().is_some()).count() as f32 / g.samples.len() as f32
}

#[test]
fn the_avatar_is_drawn_in_third_person() {
    let Some(ctx) = gpu() else { return };
    let (w, r) = one_room(7, 5);
    let mut reg = AssetRegistry::builtin_starter();
    reg.add_mesh(figure(), false).unwrap();
    let mut s = GameSession::new(w, reg, PostProfile::CleanModern);
    let place = |s: &mut GameSession, i: usize, pose: Pose| {
        let z = s.world.cell(pose.cell).floor.at(pose.x, pose.y);
        let p = s.player_mut(i);
        p.pose = pose;
        p.phys.z = z;
        p.phys.vel = [0.0; 3];
        p.phys.grounded = true;
    };
    place(&mut s, 0, Pose::new(r.at(3, 2), 0.5, 0.5, 0.0));
    s.add_guest(Pose::new(r.at(5, 2), 0.5, 0.5, PI)).expect("guest");
    place(&mut s, 1, Pose::new(r.at(5, 2), 0.5, 0.5, PI));
    assert!(s.set_player_avatar(0, Some(PlayerAvatar::new("figure"))));
    s.step_players(&[PlayerInput::default(), PlayerInput::default()], 1.0 / 60.0);

    let g = shoot(&ctx, &s, 0, "38e_first_person");
    assert_eq!(mesh_share(&g), 0.0, "first person: the own avatar is not drawn");

    let g = shoot(&ctx, &s, 1, "38e_guest_view");
    let share = mesh_share(&g);
    eprintln!("the guest's view: {:.2} % mesh samples", share * 100.0);
    assert!(share > 0.01, "the guest sees player 0's avatar ({:.3} %)", share * 100.0);

    assert!(s.set_view_mode(0, ViewMode::ThirdPerson));
    s.player_mut(0).snap_view();
    s.step_players(&[PlayerInput::default(), PlayerInput::default()], 1.0 / 60.0);
    let g = shoot(&ctx, &s, 0, "38e_third_person");
    let share = mesh_share(&g);
    eprintln!("third person: {:.2} % mesh samples", share * 100.0);
    assert!(share > 0.01, "third person: the own avatar is drawn ({:.3} %)", share * 100.0);
}
