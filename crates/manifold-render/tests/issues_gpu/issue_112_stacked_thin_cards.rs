//! Issue #112 (GPU, physical shading): a view through several thin transmissive cards one behind
//! another (stacked panes, crossed flame cards) keeps transmitting: the cards behind the first
//! attenuate and tint what is seen and add their own glow, instead of the second card being
//! drawn as a sunlit opaque (white) surface. A card behind the first glows where its emissive
//! texture does, as it would seen directly, not as a uniform rectangle.

use manifold_assets::math::linear_to_srgb;
use manifold_assets::{
    AssetRegistry, AtlasImage, CoordSpace, MESH_TEX_SIZE, MaterialOverride, MeshAsset, MeshImportOptions, MeshMaterial,
    MeshNode, MeshPlacement, NO_MESH_TEX, PartBuilder,
};
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{GeometryMode, LevelMeta, Pose, SkySettings, World};
use manifold_render::test_support::{
    manual_exposure, physical_context_or_skip, read_light_targets, read_resolved_linear, render_frames, renderer_for,
};
use manifold_render::{
    DebugView, Denoise, FrameScene, GpuContext, QualityPreset, RayQuality, RenderConfig, STYL_TO_NITS, ShadingModel,
    UpscaleMode, ev100_to_exposure,
};
use std::f32::consts::PI;

const W: u32 = 160;
const H: u32 = 90;
const MAT_FLOOR: u8 = 200;
const MAT_RED_WALL: u8 = 202;
const SURFACE_CLASS_THIN_GLASS: u32 = 1;
const GLASS_T: f32 = 0.92;
const WALL_A: [f32; 3] = [0.80, 0.12, 0.08];
const EV100: f32 = 13.0;

fn srgb_byte(lin: f32) -> u8 {
    (linear_to_srgb(lin) * 255.0).round() as u8
}

fn rgb_override(lin: [f32; 3]) -> MaterialOverride {
    let alb = AtlasImage {
        width: 4,
        height: 4,
        rgba: [srgb_byte(lin[0]), srgb_byte(lin[1]), srgb_byte(lin[2]), 255].repeat(16),
    };
    let orm = AtlasImage { width: 4, height: 4, rgba: [255, 255, 0, 255].repeat(16) };
    let mut ov = MaterialOverride::new(alb);
    ov.orm = Some(orm);
    ov
}

/// A vertical thin glass card at `x = 0`, `y in [-0.45, 0.45]`, `z in [0, 0.9]`, clear and
/// white, optionally glowing. With `top_half_mask` its glow comes from an emissive texture that
/// is white over the card's upper half and black below (`v = 0` at the top edge).
fn thin_card(id: &str, transmission: f32, emissive: [f32; 3], top_half_mask: bool) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.set_texture(NO_MESH_TEX);
    let (hy, h) = (0.45, 0.9);
    let quad = [[0.0, -hy, 0.0], [0.0, hy, 0.0], [0.0, hy, h], [0.0, -hy, h]];
    pb.add_quad_uv(quad, [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]], [-1.0, 0.0, 0.0], [1.0; 4], 0.02, 0.0);
    let mut part = pb.finish();
    part.surface.material = 1;
    let mut textures = Vec::new();
    if top_half_mask {
        let side = MESH_TEX_SIZE as usize;
        let mut layer = Vec::with_capacity(side * side * 4);
        for row in 0..side {
            let v = if row < side / 2 { 255 } else { 0 };
            for _ in 0..side {
                layer.extend_from_slice(&[v, v, v, 255]);
            }
        }
        textures.push(layer);
    }
    let mat_def = MeshMaterial {
        roughness: 0.02,
        metallic: 0.0,
        double_sided: true,
        transmission,
        ior: 1.5,
        emissive,
        emissive_layer: if top_half_mask { 0 } else { NO_MESH_TEX },
        // The glow is looked at here, not used as a light.
        emits_light: false,
        ..MeshMaterial::default()
    };
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish_full_with_options(
        id,
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![part],
        Vec::new(),
        textures,
        MeshImportOptions::scale(1.0).keep_origin(),
    )
    .with_materials(vec![mat_def])
}

/// A sunlit red wall seen from the west through cards standing in the middle cell. The sun is
/// high enough to pass over the cards and light the wall, and it lights the cards themselves.
struct Room {
    world: World,
    sky: SkySettings,
    middle: u32,
    cam: Camera,
}

fn room() -> Room {
    let mut wb = WorldBuilder::new();
    let room = wb.euclidean_room(3, 3, 0.0, 3.0, MAT_FLOOR, MAT_RED_WALL, mat::SKY, false, 0);
    let sky = SkySettings {
        enabled: true,
        zenith_color: [0.0; 3],
        horizon_color: [0.0; 3],
        sun_intensity: 0.0,
        sun_dir: [-0.5, 0.0, 0.866_025_4],
        sun_color: [1.0, 1.0, 1.0],
        sun_illuminance_lux: 100_000.0,
        ..SkySettings::default()
    };
    let world = wb.finish(LevelMeta {
        name: "issue_112".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky,
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let cam = Camera { cell: room.at(0, 1), pos: [0.65, 0.50, 0.75], yaw: 0.0, pitch: 0.0, ..Camera::default() };
    Room { world, sky, middle: room.at(1, 1), cam }
}

fn registry() -> AssetRegistry {
    let mut reg = AssetRegistry::empty();
    reg.set_material_override(MAT_FLOOR, rgb_override([0.05, 0.05, 0.05])).expect("floor");
    reg.set_material_override(MAT_RED_WALL, rgb_override(WALL_A)).expect("wall");
    reg
}

/// Mean scene radiance (cd/m2) over each of `patches` (`(x0, y0, x1, y1)` in pixels from the
/// centre of the view, `y` down), every pixel of them thin glass.
fn measure(
    ctx: &GpuContext,
    room: &Room,
    reg: &AssetRegistry,
    placements: &[MeshPlacement<'_>],
    denoise: Denoise,
    patches: &[(i32, i32, i32, i32)],
) -> Vec<[f32; 3]> {
    let mut r = renderer_for(
        ctx,
        RenderConfig {
            quality: RayQuality::High,
            upscale_mode: UpscaleMode::Bilinear,
            quality_preset: QualityPreset::NativeAA,
            output_size: (W, H),
            debug_view: DebugView::None,
            shading: ShadingModel::Physical,
            denoise,
            ..RenderConfig::default()
        },
    );
    r.set_probe_updates(false);
    let packed = pack_cells(&room.world, &LightBake::flat(room.world.len(), 0.0));
    r.upload_cells(&ctx.device, &ctx.queue, &packed);
    r.upload_material_overrides(&ctx.device, &ctx.queue, reg);
    r.upload_mesh_assets(&ctx.device, &ctx.queue, reg);
    let frame = reg.build_gpu_frame(&room.world, placements);
    let _ = render_frames(ctx, &mut r, 4, |reset| FrameScene {
        world: Some(&room.world),
        camera: room.cam,
        meshes: Some(&frame),
        sky: room.sky,
        fog_density: 0.0,
        post: manual_exposure(EV100),
        reset_history: reset,
        ..FrameScene::default()
    });
    let p_exp = ev100_to_exposure(EV100);
    let lin = read_resolved_linear(ctx, &r);
    let lt = read_light_targets(ctx, &r);
    let aux = lt.aux.as_ref().expect("aux");
    let (rw, rh) = r.render_size();
    let (cx, cy) = ((rw / 2) as i32, (rh / 2) as i32);
    patches
        .iter()
        .map(|&(x0, y0, x1, y1)| {
            let mut sum = [0.0f64; 3];
            let mut n = 0.0f64;
            for y in (cy + y0)..(cy + y1) {
                for x in (cx + x0)..(cx + x1) {
                    let idx = (y as u32 * rw + x as u32) as usize;
                    let cls = ((aux[idx][3].round().max(0.0) as u32) >> 1) & 7;
                    assert_eq!(cls, SURFACE_CLASS_THIN_GLASS, "the first card is thin glass at ({x},{y})");
                    for ch in 0..3 {
                        sum[ch] += f64::from(lin[idx][ch]) / f64::from(p_exp);
                    }
                    n += 1.0;
                }
            }
            sum.map(|s| (s / n) as f32)
        })
        .collect()
}

/// Per card: the transmission factor times the Fresnel loss at normal incidence (IOR 1.5).
fn per_card() -> f32 {
    GLASS_T * (1.0 - 0.04)
}

/// The sunlit wall as a transmission ray shades it (Lambertian, see r32b_transmission.rs).
fn wall() -> [f32; 3] {
    let kd = 1.0 - (0.04 + 0.96 / 21.0);
    WALL_A.map(|a| 100_000.0 * 0.5 / PI * kd * a)
}

fn card_at(room: &Room, mesh_id: &'static str, x: f32) -> MeshPlacement<'static> {
    MeshPlacement { mesh_id, pose: Pose::new(room.middle, x, 0.50, 0.0), z_offset: 0.30, ..Default::default() }
}

#[test]
fn stacked_thin_cards_keep_transmitting() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = physical_context_or_skip("issue_112_stacked_thin_cards") else { return };
    let room = room();
    let glow = 0.5f32;
    let mut reg = registry();
    reg.add_mesh(thin_card("card", GLASS_T, [0.0; 3], false), false).expect("card");
    reg.add_mesh(thin_card("glow_card", GLASS_T, [0.0, glow, 0.0], false), false).expect("glowing card");

    // The 12 x 12 pixels at the centre.
    let centre = [(-6, -6, 6, 6)];
    let at = |id, x| card_at(&room, id, x);
    let m = |placements: &[MeshPlacement<'_>]| measure(&ctx, &room, &reg, placements, Denoise::Filtered, &centre)[0];
    let one = m(&[at("card", 0.30)]);
    let three = m(&[at("card", 0.30), at("card", 0.45), at("card", 0.60)]);
    let six = m(&[
        at("card", 0.30),
        at("card", 0.38),
        at("card", 0.46),
        at("card", 0.54),
        at("card", 0.62),
        at("card", 0.70),
    ]);
    let glowing = m(&[at("card", 0.30), at("glow_card", 0.45), at("card", 0.60)]);

    let per_card = per_card();
    let wall = wall();
    eprintln!(
        "issue 112: wall {wall:?}; through 1 card {one:?}, 3 cards {three:?}, 6 cards {six:?}, \
         3 with a glowing middle {glowing:?}; per card {per_card:.4}"
    );
    for ch in 0..3 {
        let r1 = one[ch] / wall[ch];
        assert!((r1 / per_card - 1.0).abs() < 0.05, "one card, channel {ch}: {r1} vs {per_card}");
        let r3 = three[ch] / wall[ch];
        let want3 = per_card.powi(3);
        assert!((r3 / want3 - 1.0).abs() < 0.08, "three cards, channel {ch}: {r3} vs {want3}");
        let r6 = six[ch] / wall[ch];
        let want6 = per_card.powi(6);
        assert!((r6 / want6 - 1.0).abs() < 0.10, "six cards, channel {ch}: {r6} vs {want6}");
    }
    // The wall stays red through the stack: no white diffuse term from a card drawn as opaque.
    for (name, c) in [("three", three), ("six", six)] {
        assert!(c[1] < 0.2 * c[0] && c[2] < 0.2 * c[0], "{name} cards must show the red wall, got {c:?}");
        assert!(c[0] < one[0], "{name} cards cannot be brighter than one: {c:?} vs {one:?}");
    }
    // A glowing card in the middle adds its own glow, dimmed by the card in front of it.
    let want_green = per_card * glow * STYL_TO_NITS + per_card.powi(3) * wall[1];
    assert!((glowing[1] / want_green - 1.0).abs() < 0.08, "glowing middle card: green {} vs {want_green}", glowing[1]);
    assert!((glowing[0] / three[0] - 1.0).abs() < 0.03, "its glow adds no red: {glowing:?} vs {three:?}");
}

/// Exact unpolarised Fresnel reflectance from air into glass of index `ior` at incidence cosine
/// `cos_i`.
fn fresnel(cos_i: f32, ior: f32) -> f32 {
    let sin_t = (1.0 - cos_i * cos_i).sqrt() / ior;
    let cos_t = (1.0 - sin_t * sin_t).sqrt();
    let rs = (cos_i - ior * cos_t) / (cos_i + ior * cos_t);
    let rp = (ior * cos_i - cos_t) / (ior * cos_i + cos_t);
    0.5 * (rs * rs + rp * rp)
}

#[test]
fn stacked_cards_seen_at_an_angle_lose_the_angles_fresnel_share() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = physical_context_or_skip("issue_112_oblique_cards") else { return };
    let room = room();
    let mut reg = registry();
    reg.add_mesh(thin_card("card", GLASS_T, [0.0; 3], false), false).expect("card");

    // Parallel cards turned 70 degrees about the vertical, so the view crosses each of them
    // 70 degrees from its normal, as the first one.
    let yaw = 70f32.to_radians();
    let stack = |n: usize| -> Vec<MeshPlacement<'static>> {
        (0..n)
            .map(|i| {
                let x = 0.30 + 0.15 * i as f32;
                MeshPlacement { pose: Pose::new(room.middle, x, 0.50, yaw), ..card_at(&room, "card", x) }
            })
            .collect()
    };
    let centre = [(-6, -6, 6, 6)];
    let m = |n: usize| measure(&ctx, &room, &reg, &stack(n), Denoise::Raw, &centre)[0];
    let (one, three, five) = (m(1), m(3), m(5));
    // The first card's reflection and transmission are the same in all three, so
    // (three - five) / (one - three) is what two more cards let through.
    let ratio = [0, 1, 2].map(|ch| (three[ch] - five[ch]) / (one[ch] - three[ch]));
    let at_angle = (GLASS_T * (1.0 - fresnel(yaw.cos(), 1.5))).powi(2);
    let at_normal = per_card().powi(2);
    eprintln!(
        "issue 112 oblique: 1 card {one:?}, 3 {three:?}, 5 {five:?}; two more cards pass {ratio:?}, \
         {at_angle:.4} with the 70-degree Fresnel term, {at_normal:.4} with the normal-incidence one"
    );
    // The red channel carries the wall; the others are too dim to divide reliably.
    assert!((ratio[0] / at_angle - 1.0).abs() < 0.05, "two more cards pass {} vs {at_angle}", ratio[0]);
}

#[test]
fn a_stacked_card_glows_only_where_its_emissive_texture_does() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = physical_context_or_skip("issue_112_textured_glow") else { return };
    let room = room();
    let glow = 2.0f32;
    let mut reg = registry();
    reg.add_mesh(thin_card("card", GLASS_T, [0.0; 3], false), false).expect("card");
    reg.add_mesh(thin_card("mask_card", GLASS_T, [0.0, glow, 0.0], true), false).expect("masked glowing card");

    // Above and below the centre line, where the middle card's mask is white and black. The
    // camera is level with the middle of the cards, so the mask's edge runs through the centre.
    let patches = [(-6, -14, 6, -6), (-6, 6, 6, 14)];
    let at = |id, x| card_at(&room, id, x);
    let plain =
        measure(&ctx, &room, &reg, &[at("card", 0.30), at("card", 0.45), at("card", 0.60)], Denoise::Raw, &patches);
    let masked = measure(
        &ctx,
        &room,
        &reg,
        &[at("card", 0.30), at("mask_card", 0.45), at("card", 0.60)],
        Denoise::Raw,
        &patches,
    );
    let per_card = per_card();
    let added = [0, 1].map(|i| masked[i][1] - plain[i][1]);
    let want = per_card * glow * STYL_TO_NITS;
    eprintln!("issue 112 textured glow: plain {plain:?}, masked {masked:?}; green added {added:?} vs {want}");
    // Where the mask is white the card adds its full glow, dimmed by the card in front of it ...
    assert!((added[0] / want - 1.0).abs() < 0.08, "glow above the edge: {} vs {want}", added[0]);
    // ... and where it is black, nothing: before the fix the whole card glowed as a rectangle.
    assert!(added[1].abs() < 0.03 * want, "no glow below the edge: {} vs {want}", added[1]);
    for i in 0..2 {
        assert!((masked[i][0] / plain[i][0] - 1.0).abs() < 0.03, "the glow adds no red: {masked:?} vs {plain:?}");
    }
}
