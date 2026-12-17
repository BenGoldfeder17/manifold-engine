//! GPU checks of sprite kinds and decals added from data (issue #31): they render with their
//! own images and looks, and the built-in decals look exactly the same when the atlas grows.
//! Skips without a hardware GPU.

use manifold_assets::{AssetRegistry, AtlasImage, DecalLook};
use manifold_core::blueprint::LevelBlueprint;
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::{CEIL, EYE, mat};
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::{Camera, SpriteInst};
use manifold_core::world::{CellId, LevelMeta, Pose, World};
use manifold_render::{
    BackendPreference, DebugView, FrameScene, GpuContext, RayQuality, RenderConfig, Renderer, UpscaleMode,
    create_headless_context,
};

const W: u32 = 192;
const H: u32 = 108;

fn gpu() -> Option<GpuContext> {
    match create_headless_context(BackendPreference::Auto) {
        Ok(c) => Some(c),
        Err(e) => {
            manifold_render::test_support::gpu_unavailable("GPU test", &e);
            None
        }
    }
}

fn solid(w: u32, h: u32, c: [u8; 4]) -> AtlasImage {
    let mut img = AtlasImage::new(w, h);
    img.fill_rect(0, 0, w as i32, h as i32, c);
    img
}

/// A 1x4 corridor; the camera stands in cell 0 looking north (down the corridor).
fn corridor() -> (World, Vec<CellId>) {
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(1, 4, 0.0, CEIL, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, false, 1);
    let cells = (0..4).map(|y| r.at(0, y)).collect();
    let w = b.finish(LevelMeta {
        spawn: Pose::new(r.at(0, 0), 0.5, 0.2, std::f32::consts::FRAC_PI_2),
        ..LevelMeta::default()
    });
    (w, cells)
}

/// The only place this file builds a `SpriteInst`.
fn sprite(cell: CellId, kind: u8) -> SpriteInst {
    SpriteInst {
        cell,
        pos: [0.5, 0.5, 0.2],
        half_width: 0.3,
        height: 0.8,
        kind,
        yaw: -std::f32::consts::FRAC_PI_2,
        ..SpriteInst::default()
    }
}

/// The only place this file builds a `FrameScene`.
fn scene<'a>(world: &'a World, sprites: &'a [SpriteInst], pitch: f32) -> FrameScene<'a> {
    let sp = world.meta.spawn;
    FrameScene {
        world: Some(world),
        camera: Camera {
            cell: sp.cell,
            pos: [sp.x, sp.y, EYE],
            yaw: sp.yaw,
            pitch,
            fov_y: 60.0_f32.to_radians(),
            ..Camera::default()
        },
        sprites,
        fog_density: 0.0,
        reset_history: true,
        ..FrameScene::default()
    }
}

fn render(
    ctx: &GpuContext,
    world: &World,
    reg: Option<&AssetRegistry>,
    view: DebugView,
    quality: RayQuality,
    sprites: &[SpriteInst],
    pitch: f32,
) -> Vec<u8> {
    let cfg = RenderConfig {
        quality,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (W, H),
        debug_view: view,
        ..RenderConfig::default()
    };
    let mut r = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(world, &LightBake::flat(world.len(), 0.35)));
    if let Some(reg) = reg {
        r.upload_vfx_atlases(&ctx.device, &ctx.queue, reg);
    }
    r.render_to_rgba8(&ctx.device, &ctx.queue, &scene(world, sprites, pitch)).0
}

/// Indices of pixels where `a` and `b` differ.
fn changed(a: &[u8], b: &[u8]) -> Vec<usize> {
    a.as_chunks::<4>()
        .0
        .iter()
        .zip(b.as_chunks::<4>().0.iter())
        .enumerate()
        .filter(|(_, (p, q))| p[..3] != q[..3])
        .map(|(i, _)| i)
        .collect()
}

fn mean_rgb(img: &[u8], px: &[usize]) -> [f32; 3] {
    let mut s = [0.0f32; 3];
    for &i in px {
        for c in 0..3 {
            s[c] += img[i * 4 + c] as f32;
        }
    }
    s.map(|v| v / px.len().max(1) as f32)
}

#[test]
fn added_sprite_kinds_render_with_their_own_frames_in_every_atlas_block() {
    let Some(ctx) = gpu() else { return };
    let (world, cells) = corridor();
    let mut reg = AssetRegistry::builtin_starter();
    let magenta = reg.add_sprite_kind("magenta", &solid(64, 24, [230, 20, 230, 255])).unwrap();
    // Enough kinds to start a second column block of the atlas; the last one is yellow.
    let mut last = magenta;
    for k in 0..40 {
        let c = if k == 39 { [240, 230, 10, 255] } else { [20, 20, 20, 255] };
        last = reg.add_sprite_kind(&format!("filler_{k}"), &solid(64, 24, c)).unwrap();
    }
    assert!(last as u32 >= manifold_assets::SPRITE_KINDS_PER_BLOCK);

    let empty = render(&ctx, &world, Some(&reg), DebugView::Albedo, RayQuality::Off, &[], 0.0);
    for (kind, rgb) in [(magenta, [230.0, 20.0, 230.0]), (last, [240.0, 230.0, 10.0])] {
        let img = render(&ctx, &world, Some(&reg), DebugView::Albedo, RayQuality::Off, &[sprite(cells[1], kind)], 0.0);
        let px = changed(&empty, &img);
        assert!(px.len() > 300, "kind {kind} covers {} px", px.len());
        let m = mean_rgb(&img, &px);
        for c in 0..3 {
            assert!((m[c] - rgb[c]).abs() < 40.0, "kind {kind}: mean colour {m:?}, expected about {rgb:?}");
        }
    }
}

#[test]
fn added_decals_show_on_cells_and_glow_only_when_their_look_says_so() {
    let Some(ctx) = gpu() else { return };
    let (mut world, cells) = corridor();
    let mut reg = AssetRegistry::builtin_starter();
    let green = reg.add_decal("green", &solid(32, 32, [20, 220, 40, 255]), DecalLook::default()).unwrap();
    let glow = DecalLook { emissive: 3.0, ..DecalLook::default() };
    let hot = reg.add_decal("hot", &solid(32, 32, [250, 120, 10, 255]), glow).unwrap();
    assert_eq!(reg.decal_id("hot"), Some(hot));

    let look_down = -0.6;
    let plain = render(&ctx, &world, Some(&reg), DebugView::Albedo, RayQuality::Off, &[], look_down);
    let plain_em = render(&ctx, &world, Some(&reg), DebugView::SpecularEmissive, RayQuality::Off, &[], look_down);
    for (id, rgb, glows) in [(green, [20.0, 220.0, 40.0], false), (hot, [250.0, 120.0, 10.0], true)] {
        world.cell_mut(cells[1]).decal = id;
        let alb = render(&ctx, &world, Some(&reg), DebugView::Albedo, RayQuality::Off, &[], look_down);
        let px = changed(&plain, &alb);
        assert!(px.len() > 300, "decal {id} covers {} px", px.len());
        let m = mean_rgb(&alb, &px);
        let dominant = if rgb[1] > rgb[0] { 1 } else { 0 };
        assert!(m[dominant] > m[2] + 60.0, "decal {id}: mean colour {m:?}");
        let em = render(&ctx, &world, Some(&reg), DebugView::SpecularEmissive, RayQuality::Off, &[], look_down);
        let lit = changed(&plain_em, &em).len();
        assert_eq!(lit > 300, glows, "decal {id}: {lit} px of emission changed");
    }
}

/// Every built-in decal on the floor of a 4x8 hall, seen from one end.
const GALLERY: &str = r#"
name = "decal gallery"
geometry_mode = "euclidean"
fog_density = 0.0

[spawn]
room = "hall"
x = 2.0
y = 0.3
yaw_deg = 90.0

[[rooms]]
id = "hall"
width = 4
depth = 8
floor_mat = "concrete"
wall_mat = "plaster"
ceil_mat = "ceil_tile"
ceil_z = 2.0
light_every = 1
"#;

#[test]
fn built_in_decals_look_the_same_when_custom_decals_extend_the_atlas() {
    let Some(ctx) = gpu() else { return };
    let names = [
        "marker",
        "stain",
        "puddle",
        "hazard_box",
        "floor_arrow",
        "manhole_cover",
        "oil_slick",
        "rune_circle",
        "crosswalk_stripe",
        "scorch_mark",
        "moss_patch",
        "footprints",
        "grate_cover",
        "cable_bundle",
        "summon_sigil",
        "helipad_h",
        "cracked_tile",
        "petal_scatter",
        "energy_scorch",
        "ice_patch",
        "acid_pool",
        "water_drain",
        "tire_tracks",
        "snow_drift",
        "ash_scatter",
        "jump_chevron",
        "magic_array",
    ];
    let mut src = GALLERY.to_string();
    for (i, n) in names.iter().enumerate() {
        let k = i + 1;
        src.push_str(&format!("\n[[rooms.decals]]\nx = {}\ny = {}\nkind = \"{n}\"\n", k % 4, k / 4 + 1));
    }
    let world = LevelBlueprint::from_toml_str(&src).and_then(|b| b.compile()).expect("gallery compiles");
    let mut reg = AssetRegistry::builtin_starter();
    for k in 0..37 {
        reg.add_decal(&format!("extra_{k}"), &solid(16, 16, [k as u8 * 6, 90, 200, 255]), DecalLook::default())
            .unwrap();
    }
    for (view, quality) in [
        (DebugView::None, RayQuality::Low),
        (DebugView::Albedo, RayQuality::Off),
        (DebugView::SpecularEmissive, RayQuality::Off),
    ] {
        let builtin = render(&ctx, &world, None, view, quality, &[], -0.25);
        let extended = render(&ctx, &world, Some(&reg), view, quality, &[], -0.25);
        assert_eq!(changed(&builtin, &extended).len(), 0, "{view:?}: built-in decals changed when the atlas grew");
    }
}
