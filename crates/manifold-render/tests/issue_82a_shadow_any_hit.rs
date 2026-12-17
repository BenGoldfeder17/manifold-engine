//! Shadow rays through meshes (issue 82). Shadow jobs (area lights and the sun) only need a
//! yes/no answer, which invites stopping their walk at the first mesh that blocks them; these
//! tests pin what the walk must keep, with or without such an exit: a cut-out (transparent)
//! texel blocks nothing, an instance later in the cell's run still blocks after an earlier
//! instance's cut-out texels let the ray through, and the reflection ray of a pixel whose sun ray
//! a mesh blocks still finds the nearest mesh. Skips when no hardware GPU is available.
//!
//! Set `MANIFOLD_82A_OUT=<dir>` to also write the rendered PNGs.

use manifold_assets::{
    AssetRegistry, CoordSpace, MeshAsset, MeshGpuFrame, MeshImportOptions, MeshNode, PartBuilder,
    starter::MeshPlacement,
};
use manifold_core::blueprint::LevelBlueprint;
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{Pose, World};
use manifold_render::{
    BackendPreference, DebugView, FrameScene, GpuContext, QualityPreset, RayQuality, RenderConfig, Renderer,
    UpscaleMode, create_headless_context,
};

const SIZE: (u32, u32) = (320, 180);

/// Open-sky yard, 4 x 3 cells, glossy marble floor, sun from -X at 45 degrees. The spawn cell
/// (room x 2, y 1) holds every mesh; from there a sun ray reaches the sky (ceiling 2.0) before the
/// west wall.
fn yard() -> World {
    LevelBlueprint::from_toml_str(
        r#"
name = "shadow any hit"
geometry_mode = "euclidean"
fog_density = 0.0
[sky]
enabled = true
zenith_color = [0.1, 0.24, 0.58]
horizon_color = [0.55, 0.7, 0.88]
sun_dir = [-0.7, 0.0, 0.71]
sun_color = [1.0, 0.96, 0.88]
sun_intensity = 2.6
[spawn]
room = "yard"
x = 2.5
y = 1.5
[[rooms]]
id = "yard"
width = 4
depth = 3
ceil_z = 2.0
floor_mat = "marble_white"
wall_mat = "plaster"
open_sky = true
light_every = 0
"#,
    )
    .and_then(|b| b.compile())
    .expect("test world")
}

/// A mesh authored in cells (scale 1, centred on X/Y, lowest point at z = 0).
fn mesh(id: &str, part: PartBuilder, textures: Vec<Vec<u8>>) -> MeshAsset {
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish_full_with_options(
        id,
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![part.finish()],
        vec![],
        textures,
        MeshImportOptions::scale(1.0),
    )
}

/// A 0.5 x 0.5-cell magenta card in the plane x = 0 facing -X. Its texture is fully transparent
/// on the half u < 0.5, which is the half at local +Y (alpha cut-out at 0.5).
fn cut_card() -> MeshAsset {
    let tex: Vec<u8> = (0..256 * 256).flat_map(|i| [230, 40, 200, if i % 256 < 128 { 0 } else { 255 }]).collect();
    let mut pb = PartBuilder::new(0);
    pb.set_texture(0);
    pb.set_alpha_cutoff(0.5);
    pb.add_quad_uv(
        [[0.0, 0.25, 0.0], [0.0, -0.25, 0.0], [0.0, -0.25, 0.5], [0.0, 0.25, 0.5]],
        [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
        [-1.0, 0.0, 0.0],
        [1.0; 4],
        0.6,
        0.0,
    );
    mesh("cut_card", pb, vec![tex])
}

fn block(id: &str, half: [f32; 2], height: f32) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.add_box([-half[0], -half[1], 0.0], [half[0], half[1], height], [0.5, 0.5, 0.52, 1.0], 0.85, 0.0);
    mesh(id, pb, vec![])
}

/// A 0.36 x `height` panel in the plane y = 0 facing -Y.
fn panel(id: &str, color: [f32; 4], emit: f32, height: f32) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.add_quad(
        [[0.18, 0.0, 0.0], [-0.18, 0.0, 0.0], [-0.18, 0.0, height], [0.18, 0.0, height]],
        [0.0, -1.0, 0.0],
        color,
        0.9,
        emit,
    );
    mesh(id, pb, vec![])
}

fn registry() -> AssetRegistry {
    let mut reg = AssetRegistry::builtin_starter();
    reg.add_mesh(cut_card(), false).unwrap();
    reg.add_mesh(block("tall_block", [0.15, 0.15], 0.8), false).unwrap();
    reg.add_mesh(block("low_block", [0.125, 0.15], 0.6), false).unwrap();
    reg.add_mesh(panel("bright_panel", [0.1, 1.0, 0.15, 1.0], 2.0, 1.0), false).unwrap();
    reg.add_mesh(panel("black_panel", [0.0, 0.0, 0.0, 1.0], 0.0, 1.0), false).unwrap();
    reg.add_mesh(panel("backdrop", [0.3, 0.3, 0.3, 1.0], 0.0, 1.2), false).unwrap();
    reg
}

/// Placements in the spawn cell, in this order: `(mesh, x, y)`.
fn frame(reg: &AssetRegistry, w: &World, meshes: &[(&'static str, f32, f32)]) -> MeshGpuFrame {
    let cell = w.meta.spawn.cell;
    let placements: Vec<MeshPlacement> = meshes
        .iter()
        .map(|&(mesh_id, x, y)| MeshPlacement { mesh_id, pose: Pose::new(cell, x, y, 0.0), ..Default::default() })
        .collect();
    reg.build_gpu_frame(w, &placements)
}

/// Mesh ids of the spawn cell's instances in the order the walk scans them (the renderer sorts
/// instances by cell, keeping the order within a cell).
fn cell_run(reg: &AssetRegistry, w: &World, f: &MeshGpuFrame) -> Vec<String> {
    let cell = w.meta.spawn.cell;
    f.instances.iter().filter(|i| i.cell == cell).map(|i| reg.meshes()[i.meta[0] as usize].id.clone()).collect()
}

/// Camera in the spawn cell at `from`, looking at `at` (which lands on the image centre).
fn aimed(w: &World, from: [f32; 3], at: [f32; 3]) -> Camera {
    let d = [at[0] - from[0], at[1] - from[1], at[2] - from[2]];
    Camera {
        cell: w.meta.spawn.cell,
        pos: from,
        yaw: d[1].atan2(d[0]),
        pitch: d[2].atan2(d[0].hypot(d[1])),
        fov_y: 50f32.to_radians(),
        ..Camera::default()
    }
}

/// Lit image at native resolution, no fog.
fn render(
    ctx: &GpuContext,
    reg: &AssetRegistry,
    w: &World,
    f: &MeshGpuFrame,
    quality: RayQuality,
    camera: Camera,
    name: &str,
) -> Vec<u8> {
    let cfg = RenderConfig {
        quality,
        upscale_mode: UpscaleMode::Bilinear,
        quality_preset: QualityPreset::NativeAA,
        output_size: SIZE,
        debug_view: DebugView::None,
        ..RenderConfig::default()
    };
    let mut r = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(w, &LightBake::flat(w.len(), 0.35)));
    r.upload_mesh_textures(&ctx.device, &ctx.queue, &reg.mesh_textures);
    let scene = FrameScene {
        world: Some(w),
        camera,
        meshes: Some(f),
        sky: w.meta.sky,
        fog_density: 0.0,
        reset_history: true,
        ..FrameScene::default()
    };
    let rgba = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene).0;
    if let Some(dir) = std::env::var_os("MANIFOLD_82A_OUT") {
        let dir = std::path::PathBuf::from(dir);
        std::fs::create_dir_all(&dir).unwrap();
        let img = manifold_assets::AtlasImage { width: SIZE.0, height: SIZE.1, rgba: rgba.clone() };
        std::fs::write(dir.join(format!("{name}.png")), img.encode_png().unwrap()).unwrap();
    }
    rgba
}

/// Mean RGB of the 5 x 5 pixels at the image centre.
fn centre(rgba: &[u8]) -> [f32; 3] {
    let (cx, cy) = (SIZE.0 / 2, SIZE.1 / 2);
    let mut s = [0.0f32; 3];
    for y in cy - 2..=cy + 2 {
        for x in cx - 2..=cx + 2 {
            let i = ((y * SIZE.0 + x) * 4) as usize;
            for c in 0..3 {
                s[c] += rgba[i + c] as f32 / 25.0;
            }
        }
    }
    s
}

fn luma(p: [f32; 3]) -> f32 {
    (p[0] + p[1] + p[2]) / 3.0
}

fn gpu() -> Option<GpuContext> {
    match create_headless_context(BackendPreference::Auto) {
        Ok(c) => Some(c),
        Err(e) => {
            manifold_render::test_support::gpu_unavailable("GPU test", &e);
            None
        }
    }
}

// Tests 1 and 2: floor point P = (0.85, 0.5) of the spawn cell. Its sun ray (towards -X, rising
// 1:1) crosses the card's plane x = 0.65 at height 0.2 through the card's transparent half
// (y 0.3..0.55), then meets the tall block (x 0.15..0.45, y 0.35..0.65, height 0.8) at height
// 0.4. Floor point Q = (0.85, 0.18) lies in the shadow of the card's opaque half (y 0.05..0.3).
// RayQuality::Low: shadows only, so neither the card nor the block can reach P through a
// reflection.
const P: [f32; 3] = [0.85, 0.5, 0.0];
const Q: [f32; 3] = [0.85, 0.18, 0.0];
const CARD: (&str, f32, f32) = ("cut_card", 0.65, 0.3);
const TALL: (&str, f32, f32) = ("tall_block", 0.3, 0.5);

#[test]
fn later_instance_blocks_after_a_cut_out_card() {
    let Some(ctx) = gpu() else { return };
    let w = yard();
    let reg = registry();
    let both = frame(&reg, &w, &[CARD, TALL]);
    assert_eq!(cell_run(&reg, &w, &both), ["cut_card", "tall_block"], "the card must come first in the cell's run");
    let card_only = frame(&reg, &w, &[CARD]);
    let cam = aimed(&w, [0.98, 0.5, 1.0], P);
    let shadowed = centre(&render(&ctx, &reg, &w, &both, RayQuality::Low, cam, "card_then_block"));
    let lit = centre(&render(&ctx, &reg, &w, &card_only, RayQuality::Low, cam, "card_only"));
    eprintln!("P with card and block {shadowed:?}, card only {lit:?}");
    assert!(
        luma(shadowed) + 40.0 < luma(lit),
        "the block behind the card's transparent half casts no shadow on P: {shadowed:?} vs {lit:?} without the block"
    );
}

#[test]
fn cut_out_parts_cast_no_shadow() {
    let Some(ctx) = gpu() else { return };
    let w = yard();
    let reg = registry();
    let card_only = frame(&reg, &w, &[CARD]);
    let bare = frame(&reg, &w, &[]);
    let at_p = aimed(&w, [0.98, 0.5, 1.0], P);
    let p_card = centre(&render(&ctx, &reg, &w, &card_only, RayQuality::Low, at_p, "p_card"));
    let p_bare = centre(&render(&ctx, &reg, &w, &bare, RayQuality::Low, at_p, "p_bare"));
    eprintln!("P with the card {p_card:?}, without meshes {p_bare:?}");
    assert!(
        (0..3).all(|c| (p_card[c] - p_bare[c]).abs() < 3.0),
        "the card's transparent half shadows P: {p_card:?} vs {p_bare:?} without meshes"
    );
    // The card does block light where it is opaque, so its transparent half was really tested.
    let at_q = aimed(&w, [0.98, 0.18, 1.0], Q);
    let q_card = centre(&render(&ctx, &reg, &w, &card_only, RayQuality::Low, at_q, "q_card"));
    let q_bare = centre(&render(&ctx, &reg, &w, &bare, RayQuality::Low, at_q, "q_bare"));
    eprintln!("Q with the card {q_card:?}, without meshes {q_bare:?}");
    assert!(
        luma(q_card) + 40.0 < luma(q_bare),
        "the card's opaque half casts no shadow on Q: {q_card:?} vs {q_bare:?}"
    );
}

// Test 3: glossy floor point R = (0.8, 0.3) seen from the south. The low block (x 0.3..0.55,
// y 0.15..0.45, height 0.6) takes R's sun (its sun ray meets the block at height 0.25). R's
// reflection ray rises north and meets the panel at y = 0.85 at about height 0.8; behind it, at
// y = 0.95 and earlier in the cell's run, stands a grey backdrop, so the reflection ray must also
// keep looking past the first mesh it hits. GI is off at High, so the panel reaches R only
// through the reflection.
const R: [f32; 3] = [0.8, 0.3, 0.0];
const LOW: (&str, f32, f32) = ("low_block", 0.425, 0.3);
const BACKDROP: (&str, f32, f32) = ("backdrop", 0.8, 0.95);

#[test]
fn reflection_in_a_mesh_shadow_still_reflects() {
    let Some(ctx) = gpu() else { return };
    let w = yard();
    let reg = registry();
    let cam = aimed(&w, [0.8, 0.02, 0.4], R);
    let scene = |panel: &'static str, with_block: bool| {
        let mut m = vec![];
        if with_block {
            m.push(LOW);
        }
        m.extend([BACKDROP, (panel, 0.8, 0.85)]);
        frame(&reg, &w, &m)
    };
    let bright = scene("bright_panel", true);
    assert_eq!(cell_run(&reg, &w, &bright), ["low_block", "backdrop", "bright_panel"]);
    let r_bright = centre(&render(&ctx, &reg, &w, &bright, RayQuality::High, cam, "r_bright_panel"));
    let r_black = centre(&render(&ctx, &reg, &w, &scene("black_panel", true), RayQuality::High, cam, "r_black_panel"));
    let r_unblocked =
        centre(&render(&ctx, &reg, &w, &scene("black_panel", false), RayQuality::High, cam, "r_no_block"));
    eprintln!("R: bright panel {r_bright:?}, black panel {r_black:?}, black panel without the block {r_unblocked:?}");
    assert!(
        luma(r_black) + 30.0 < luma(r_unblocked),
        "R is not in the block's sun shadow: {r_black:?} vs {r_unblocked:?}"
    );
    let dg = r_bright[1] - r_black[1];
    assert!(
        dg > 25.0 && dg > 2.0 * (r_bright[0] - r_black[0]).abs() && dg > 2.0 * (r_bright[2] - r_black[2]).abs(),
        "R's reflection does not show the green panel: {r_bright:?} with it, {r_black:?} with the panel black"
    );
}
