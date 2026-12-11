//! GPU checks of the sprite limits (issue #31): far more than 96 sprites reach the screen, a cell
//! only tests its own sorted run, the G-buffer stores sprite indices above 255, and sprites past
//! `MAX_SPRITES` are dropped from the end of the list and reported. Skips without a hardware GPU.

use manifold_core::builder::WorldBuilder;
use manifold_core::consts::{CEIL, EYE, mat};
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::{Camera, MAX_SPRITES, NO_OWNER, SpriteInst, sprite_kind};
use manifold_core::world::{CellId, LevelMeta, Pose, World};
use manifold_render::{
    BackendPreference, DebugView, FrameScene, GpuContext, RayQuality, RenderConfig, Renderer,
    UpscaleMode, create_headless_context,
};

const W: u32 = 192;
const H: u32 = 108;

// The cap tests below assume at least 1024 sprites; fail the build, not a test, if it shrinks.
const _: () = assert!(MAX_SPRITES >= 1024);

/// A 2x2 storage room (cells 0..4, never visible) and a 1x5 corridor (cells 4..9) the camera
/// looks down. Sprites put in the storage room sort before every corridor sprite.
struct Stage {
    world: World,
    store: [CellId; 4],
    corridor: [CellId; 5],
}

fn stage() -> Stage {
    let mut b = WorldBuilder::new();
    let store = b.euclidean_room(2, 2, 0.0, CEIL, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, false, 1);
    let hall = b.euclidean_room(1, 5, 0.0, CEIL, mat::WHITE_TILE, mat::PLASTER, mat::CEIL_TILE, false, 1);
    let world = b.finish(LevelMeta {
        spawn: Pose::new(hall.at(0, 0), 0.5, 0.2, std::f32::consts::FRAC_PI_2),
        ..LevelMeta::default()
    });
    Stage {
        world,
        store: [store.at(0, 0), store.at(1, 0), store.at(0, 1), store.at(1, 1)],
        corridor: [hall.at(0, 0), hall.at(0, 1), hall.at(0, 2), hall.at(0, 3), hall.at(0, 4)],
    }
}

/// The only place this file builds a `SpriteInst`.
fn sprite(cell: CellId, x: f32, y: f32, kind: u8) -> SpriteInst {
    SpriteInst {
        cell,
        pos: [x, y, 0.2],
        half_width: 0.3,
        height: 0.8,
        kind,
        frame: 0,
        owner: NO_OWNER,
        yaw: -std::f32::consts::FRAC_PI_2,
        glow: 0.0,
        alpha: 1.0,
        near_skip: 0.05,
        ..SpriteInst::default()
    }
}

/// The only place this file builds a `FrameScene`.
fn scene<'a>(world: &'a World, sprites: &'a [SpriteInst]) -> FrameScene<'a> {
    let sp = world.meta.spawn;
    FrameScene {
        world: Some(world),
        camera: Camera {
            cell: sp.cell,
            pos: [sp.x, sp.y, EYE * 0.7],
            yaw: sp.yaw,
            pitch: 0.0,
            fov_y: 60.0_f32.to_radians(),
            ..Camera::default()
        },
        sprites,
        fog_density: 0.0,
        reset_history: true,
        ..FrameScene::default()
    }
}

fn renderer(ctx: &GpuContext, world: &World, debug_view: DebugView) -> Renderer {
    let cfg = RenderConfig {
        quality: RayQuality::Off,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (W, H),
        debug_view,
        ..RenderConfig::default()
    };
    let mut r = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(world, &LightBake::flat(world.len(), 0.35)));
    r
}

/// Albedo image of `sprites` and the renderer's dropped-sprite count.
fn albedo(ctx: &GpuContext, st: &Stage, sprites: &[SpriteInst]) -> (Vec<u8>, usize) {
    render(ctx, st, DebugView::Albedo, sprites)
}

fn render(ctx: &GpuContext, st: &Stage, view: DebugView, sprites: &[SpriteInst]) -> (Vec<u8>, usize) {
    let mut r = renderer(ctx, &st.world, view);
    let img = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene(&st.world, sprites)).0;
    (img, r.dropped_sprites())
}

/// With `MANIFOLD_TEST_IMAGES=<dir>` set, write `img` there as `<name>.png` for a visual check.
fn save(name: &str, img: &[u8]) {
    if let Ok(dir) = std::env::var("MANIFOLD_TEST_IMAGES") {
        let png = manifold_assets::AtlasImage { width: W, height: H, rgba: img.to_vec() }.encode_png().unwrap();
        std::fs::write(std::path::Path::new(&dir).join(format!("{name}.png")), png).unwrap();
    }
}

fn diff_count(a: &[u8], b: &[u8]) -> usize {
    a.as_chunks::<4>()
        .0
        .iter()
        .zip(b.as_chunks::<4>().0.iter())
        .filter(|(p, q)| p[..3] != q[..3])
        .count()
}

fn gpu() -> Option<GpuContext> {
    match create_headless_context(BackendPreference::Auto) {
        Ok(c) => Some(c),
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            None
        }
    }
}

/// `n` dark stalker sprites spread over the hidden storage room.
fn filler(st: &Stage, n: usize) -> Vec<SpriteInst> {
    (0..n)
        .map(|k| {
            let c = st.store[k % 4];
            sprite(c, 0.2 + 0.6 * ((k / 4) % 7) as f32 / 6.0, 0.5, sprite_kind::STALKER_ENTITY)
        })
        .collect()
}

#[test]
fn a_sprite_far_down_a_long_list_still_renders_with_its_own_atlas_tile() {
    let Some(ctx) = gpu() else { return };
    let st = stage();
    let target = sprite(st.corridor[1], 0.5, 0.5, sprite_kind::VFX_FROST_SHARD);

    let (empty, _) = albedo(&ctx, &st, &[]);
    let (alone, _) = albedo(&ctx, &st, &[target]);
    let shown = diff_count(&empty, &alone);
    assert!(shown > 150, "the frost sprite must cover pixels ({shown})");

    // 600 sprites in the storage room come first after sorting, so the visible sprite is index
    // 600 in the GPU list: it must be drawn, and shaded from its own record (index > 255).
    let mut many = filler(&st, 600);
    many.push(target);
    let (crowded, dropped) = albedo(&ctx, &st, &many);
    save("sprites_far_down_the_list", &crowded);
    assert_eq!(dropped, 0);
    assert_eq!(diff_count(&alone, &crowded), 0, "the crowded frame must equal the single-sprite frame");

    // List order does not matter while everything fits.
    let mut front = vec![target];
    front.extend(filler(&st, 600));
    let (crowded_front, _) = albedo(&ctx, &st, &front);
    assert_eq!(diff_count(&alone, &crowded_front), 0);
}

#[test]
fn sprites_past_the_cap_are_dropped_from_the_end_and_counted() {
    let Some(ctx) = gpu() else { return };
    let st = stage();
    let target = sprite(st.corridor[1], 0.5, 0.5, sprite_kind::VFX_FROST_SHARD);
    let (empty, _) = albedo(&ctx, &st, &[]);
    let (alone, _) = albedo(&ctx, &st, &[target]);

    let mut first = vec![target];
    first.extend(filler(&st, MAX_SPRITES + 76));
    let (img, dropped) = albedo(&ctx, &st, &first);
    assert_eq!(dropped, 77, "the 77 sprites past the cap are dropped");
    assert_eq!(diff_count(&alone, &img), 0, "the first sprite in the list is kept");

    let mut last = filler(&st, MAX_SPRITES + 76);
    last.push(target);
    let (img, dropped) = albedo(&ctx, &st, &last);
    assert_eq!(dropped, 77);
    assert_eq!(diff_count(&empty, &img), 0, "the last sprite in the list is the one dropped");
}

#[test]
fn many_sprites_in_one_visible_cell_all_render() {
    let Some(ctx) = gpu() else { return };
    let st = stage();
    // 300 sprites in the cell the camera looks into: the per-cell run is longer than 255.
    let cell = st.corridor[1];
    let mut row: Vec<SpriteInst> = (0..300)
        .map(|k| {
            let mut s = sprite(cell, 0.1 + 0.8 * (k % 30) as f32 / 29.0, 0.2 + 0.6 * (k / 30) as f32 / 9.0, sprite_kind::VFX_FIREBALL);
            s.half_width = 0.02;
            s
        })
        .collect();
    // The nearest sprite of the run is the last one in the list and the one most in front.
    row.push(sprite(cell, 0.5, 0.05, sprite_kind::VFX_FROST_SHARD));
    let (img, dropped) = albedo(&ctx, &st, &row);
    save("sprites_crowded_cell", &img);
    assert_eq!(dropped, 0);
    let (alone, _) = albedo(&ctx, &st, &row[300..]);
    let (empty, _) = albedo(&ctx, &st, &[]);
    // The frost sprite is in front of every fireball: wherever it covers the view, the crowded
    // frame shows it unchanged; the fireballs show around it.
    let mut covered = 0;
    for (i, (a, e)) in alone
        .as_chunks::<4>()
        .0
        .iter()
        .zip(empty.as_chunks::<4>().0.iter())
        .enumerate()
    {
        if a[..3] != e[..3] {
            covered += 1;
            assert_eq!(img[i * 4..i * 4 + 3], a[..3], "front sprite covered at pixel {i}");
        }
    }
    assert!(covered > 150, "front sprite must be visible ({covered})");
    assert!(diff_count(&alone, &img) > 50, "the fireballs behind must show around it");
}

/// Pixels where the sprite covers the view: `img` differs from the empty frame.
fn covered(img: &[u8], empty: &[u8]) -> Vec<usize> {
    img.as_chunks::<4>()
        .0
        .iter()
        .zip(empty.as_chunks::<4>().0.iter())
        .enumerate()
        .filter(|(_, (p, q))| p[..3] != q[..3])
        .map(|(i, _)| i)
        .collect()
}

#[test]
fn a_tinted_spark_renders_red_in_albedo_and_emission_and_white_tint_changes_nothing() {
    let Some(ctx) = gpu() else { return };
    let st = stage();
    let mut spark = sprite(st.corridor[1], 0.5, 0.5, sprite_kind::VFX_SPARK);
    spark.glow = 2.0;
    let mut white = spark;
    white.tint = [1.0, 1.0, 1.0];
    let mut red = spark;
    red.tint = [1.0, 0.1, 0.1];
    assert_eq!(SpriteInst::default().tint, [1.0, 1.0, 1.0], "the default tint is white");

    for view in [DebugView::Albedo, DebugView::SpecularEmissive, DebugView::None] {
        let (empty, _) = render(&ctx, &st, view, &[]);
        let (plain, _) = render(&ctx, &st, view, &[spark]);
        let (white_img, _) = render(&ctx, &st, view, &[white]);
        let (red_img, _) = render(&ctx, &st, view, &[red]);
        save(&format!("tint_{view:?}_plain"), &plain);
        save(&format!("tint_{view:?}_red"), &red_img);
        assert_eq!(diff_count(&plain, &white_img), 0, "{view:?}: a white tint must change nothing");

        // The spark is cyan and white; tinted red, its pixels keep their red channel and lose
        // most of their green and blue.
        let px = covered(&plain, &empty);
        assert!(px.len() > 100, "{view:?}: spark covers {} px", px.len());
        let (mut gb_plain, mut gb_red, mut r_plain, mut r_red) = (0u64, 0u64, 0u64, 0u64);
        for &i in &px {
            r_plain += plain[i * 4] as u64;
            r_red += red_img[i * 4] as u64;
            gb_plain += plain[i * 4 + 1] as u64 + plain[i * 4 + 2] as u64;
            gb_red += red_img[i * 4 + 1] as u64 + red_img[i * 4 + 2] as u64;
        }
        assert!(gb_red * 2 < gb_plain, "{view:?}: green+blue must drop ({gb_plain} -> {gb_red})");
        assert!(r_red * 10 > r_plain * 7, "{view:?}: red must stay ({r_plain} -> {r_red})");
        assert!(r_red * 2 > gb_red, "{view:?}: tinted spark must look red (r {r_red}, g+b {gb_red})");
    }
}
