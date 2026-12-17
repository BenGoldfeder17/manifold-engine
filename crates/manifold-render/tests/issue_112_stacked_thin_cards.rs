//! Issue #112 (GPU, physical shading): a view through several thin transmissive cards one behind
//! another (stacked panes, crossed flame cards) keeps transmitting: the cards behind the first
//! attenuate and tint what is seen and add their own glow, instead of the second card being
//! drawn as a sunlit opaque (white) surface.

use manifold_assets::math::linear_to_srgb;
use manifold_assets::{
    AssetRegistry, AtlasImage, CoordSpace, MaterialOverride, MeshAsset, MeshImportOptions, MeshMaterial, MeshNode,
    MeshPlacement, NO_MESH_TEX, PartBuilder,
};
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{GeometryMode, LevelMeta, Pose, SkySettings};
use manifold_render::test_support::{
    manual_exposure, physical_context_or_skip, read_light_targets, read_resolved_linear, render_frames, renderer_for,
};
use manifold_render::{
    DebugView, FrameScene, QualityPreset, RayQuality, RenderConfig, STYL_TO_NITS, ShadingModel, UpscaleMode,
    ev100_to_exposure,
};
use std::f32::consts::PI;

const W: u32 = 160;
const H: u32 = 90;
const MAT_FLOOR: u8 = 200;
const MAT_RED_WALL: u8 = 202;
const SURFACE_CLASS_THIN_GLASS: u32 = 1;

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
/// white, optionally glowing.
fn thin_card(id: &str, transmission: f32, emissive: [f32; 3]) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.set_texture(NO_MESH_TEX);
    let (hy, h) = (0.45, 0.9);
    pb.add_quad([[0.0, -hy, 0.0], [0.0, hy, 0.0], [0.0, hy, h], [0.0, -hy, h]], [-1.0, 0.0, 0.0], [1.0; 4], 0.02, 0.0);
    let mut part = pb.finish();
    part.surface.material = 1;
    let mat_def = MeshMaterial {
        roughness: 0.02,
        metallic: 0.0,
        double_sided: true,
        transmission,
        ior: 1.5,
        emissive,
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
        Vec::new(),
        MeshImportOptions::scale(1.0).keep_origin(),
    )
    .with_materials(vec![mat_def])
}

#[test]
fn stacked_thin_cards_keep_transmitting() {
    let Some(ctx) = physical_context_or_skip("issue_112_stacked_thin_cards") else { return };

    // A sunlit red wall seen from the west through cards standing in the middle cell. The sun is
    // high enough to pass over the cards and light the wall, and it lights the cards themselves.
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
    let packed = pack_cells(&world, &LightBake::flat(world.len(), 0.0));

    let glass_t = 0.92f32;
    let glow = 0.5f32;
    let wall_a = [0.80f32, 0.12, 0.08];
    let mut reg = AssetRegistry::empty();
    reg.set_material_override(MAT_FLOOR, rgb_override([0.05, 0.05, 0.05])).expect("floor");
    reg.set_material_override(MAT_RED_WALL, rgb_override(wall_a)).expect("wall");
    reg.add_mesh(thin_card("card", glass_t, [0.0; 3]), false).expect("card");
    reg.add_mesh(thin_card("glow_card", glass_t, [0.0, glow, 0.0]), false).expect("glowing card");

    let cam = Camera { cell: room.at(0, 1), pos: [0.65, 0.50, 0.75], yaw: 0.0, pitch: 0.0, ..Camera::default() };
    let ev100 = 13.0;
    let p_exp = ev100_to_exposure(ev100);

    // Mean scene radiance (cd/m2) of the 12 x 12 pixels at the centre, all of them thin glass.
    let measure = |placements: &[MeshPlacement<'_>]| -> [f32; 3] {
        let mut r = renderer_for(
            &ctx,
            RenderConfig {
                quality: RayQuality::High,
                upscale_mode: UpscaleMode::Bilinear,
                quality_preset: QualityPreset::NativeAA,
                output_size: (W, H),
                debug_view: DebugView::None,
                shading: ShadingModel::Physical,
                ..RenderConfig::default()
            },
        );
        r.set_probe_updates(false);
        r.upload_cells(&ctx.device, &ctx.queue, &packed);
        r.upload_material_overrides(&ctx.device, &ctx.queue, &reg);
        r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);
        let frame = reg.build_gpu_frame(&world, placements);
        let _ = render_frames(&ctx, &mut r, 4, |reset| FrameScene {
            world: Some(&world),
            camera: cam,
            meshes: Some(&frame),
            sky,
            fog_density: 0.0,
            post: manual_exposure(ev100),
            reset_history: reset,
            ..FrameScene::default()
        });
        let lin = read_resolved_linear(&ctx, &r);
        let lt = read_light_targets(&ctx, &r);
        let aux = lt.aux.as_ref().expect("aux");
        let (rw, rh) = r.render_size();
        let mut sum = [0.0f64; 3];
        for y in (rh / 2 - 6)..(rh / 2 + 6) {
            for x in (rw / 2 - 6)..(rw / 2 + 6) {
                let idx = (y * rw + x) as usize;
                let cls = ((aux[idx][3].round().max(0.0) as u32) >> 1) & 7;
                assert_eq!(cls, SURFACE_CLASS_THIN_GLASS, "the first card is thin glass at ({x},{y})");
                for ch in 0..3 {
                    sum[ch] += f64::from(lin[idx][ch]) / f64::from(p_exp);
                }
            }
        }
        sum.map(|s| (s / 144.0) as f32)
    };

    let card_at = |mesh_id: &'static str, x: f32| MeshPlacement {
        mesh_id,
        pose: Pose::new(room.at(1, 1), x, 0.50, 0.0),
        z_offset: 0.30,
        ..Default::default()
    };
    let one = measure(&[card_at("card", 0.30)]);
    let three = measure(&[card_at("card", 0.30), card_at("card", 0.45), card_at("card", 0.60)]);
    let six = measure(&[
        card_at("card", 0.30),
        card_at("card", 0.38),
        card_at("card", 0.46),
        card_at("card", 0.54),
        card_at("card", 0.62),
        card_at("card", 0.70),
    ]);
    let glowing = measure(&[card_at("card", 0.30), card_at("glow_card", 0.45), card_at("card", 0.60)]);

    // Per card: the transmission factor times the Fresnel loss at normal incidence (IOR 1.5).
    let per_card = glass_t * (1.0 - 0.04);
    // The sunlit wall as a transmission ray shades it (Lambertian, see r32b_transmission.rs).
    let kd = 1.0 - (0.04 + 0.96 / 21.0);
    let wall = wall_a.map(|a| 100_000.0 * 0.5 / PI * kd * a);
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
