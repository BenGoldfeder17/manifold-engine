//! Issue #108 (GPU): in physical shading the camera headlamp's strength is
//! `FlashlightState::candela` (inverse-square, in lux), its colour is `FlashlightState::color`,
//! and the default is a 2,000 cd torch; stylised shading keeps using `intensity`.

use manifold_assets::{AssetRegistry, AtlasImage, MaterialOverride};
use manifold_core::builder::WorldBuilder;
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{GeometryMode, LevelMeta, SkySettings};
use manifold_render::test_support::{manual_exposure, physical_context_or_skip, read_resolved_linear, renderer_for};
use manifold_render::{
    DEFAULT_FLASHLIGHT_CANDELA, Denoise, FlashlightState, FrameScene, RayQuality, RenderConfig, ShadingModel,
    UpscaleMode, ev100_to_exposure,
};

const WALL_MAT: u8 = 201;
const DARK_MAT: u8 = 202;
const EV100: f32 = 6.0;

fn matte(albedo_byte: u8) -> MaterialOverride {
    let alb = AtlasImage { width: 4, height: 4, rgba: [albedo_byte, albedo_byte, albedo_byte, 255].repeat(16) };
    let orm = AtlasImage { width: 4, height: 4, rgba: [255, 255, 0, 255].repeat(16) };
    let mut ov = MaterialOverride::new(alb);
    ov.orm = Some(orm);
    ov
}

#[test]
fn headlamp_follows_candela_and_colour_in_physical_shading() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = physical_context_or_skip("issue_108_flashlight") else { return };

    // A 3-cell corridor running east; the camera looks at its east end wall from 2 cells away.
    let mut wb = WorldBuilder::new();
    let room = wb.euclidean_room(3, 1, 0.0, 1.6, DARK_MAT, WALL_MAT, DARK_MAT, false, 0);
    let world = wb.finish(LevelMeta {
        geometry_mode: GeometryMode::Euclidean,
        sky: SkySettings { enabled: false, ..SkySettings::default() },
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let packed = pack_cells(&world, &LightBake::flat(world.len(), 0.0));
    let mut reg = AssetRegistry::empty();
    reg.set_material_override(WALL_MAT, matte(188)).unwrap();
    reg.set_material_override(DARK_MAT, matte(5)).unwrap();
    // Wall surfaces sit 0.06 cells inside the cell edge.
    let dist_cells = 2.0f32;
    let camera = Camera {
        cell: room.at(0, 0),
        pos: [3.0 - 0.06 - dist_cells, 0.5, 0.8],
        yaw: 0.0,
        pitch: 0.0,
        fov_y: 30.0_f32.to_radians(),
        ..Camera::default()
    };

    // Mean linear RGB of the 8 x 8 pixels at the centre of the view.
    let render = |shading: ShadingModel, flashlight: FlashlightState| -> [f32; 3] {
        let mut r = renderer_for(
            &ctx,
            RenderConfig {
                shading,
                quality: RayQuality::Off,
                denoise: Denoise::Raw,
                upscale_mode: UpscaleMode::Bilinear,
                output_size: (64, 64),
                ..RenderConfig::default()
            },
        );
        r.set_probe_updates(false);
        r.upload_cells(&ctx.device, &ctx.queue, &packed);
        r.sync_material_overrides(&ctx.device, &ctx.queue, &reg);
        for f in 0..2 {
            let scene = FrameScene {
                world: Some(&world),
                camera,
                flashlight,
                sky: world.meta.sky,
                fog_density: 0.0,
                post: manual_exposure(EV100),
                reset_history: f == 0,
                ..FrameScene::default()
            };
            let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
        }
        let lin = read_resolved_linear(&ctx, &r);
        let mut sum = [0.0f32; 3];
        for y in 28..36 {
            for x in 28..36 {
                let p = lin[y * 64 + x];
                sum = [sum[0] + p[0], sum[1] + p[1], sum[2] + p[2]];
            }
        }
        sum.map(|v| v / 64.0)
    };
    let luma = |c: [f32; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
    let on =
        |candela: f32, color: [f32; 3]| FlashlightState { enabled: true, candela, color, ..FlashlightState::default() };

    let off = luma(render(ShadingModel::Physical, FlashlightState::default()));
    let white_1k = luma(render(ShadingModel::Physical, on(1_000.0, [1.0; 3])));
    let white_2k = luma(render(ShadingModel::Physical, on(2_000.0, [1.0; 3])));
    let default_on = render(ShadingModel::Physical, FlashlightState { enabled: true, ..FlashlightState::default() });
    let red = render(ShadingModel::Physical, on(2_000.0, [1.0, 0.0, 0.0]));

    // Analytic: E = I / d^2 lux on the wall, a matte wall of albedo `rho` shows rho * E / pi
    // cd/m2, times the frame's exposure and the beam's reach window at 2 of 12 cells.
    let rho = (188.0f32 / 255.0).powf(2.2);
    let d_m = dist_cells * 2.0;
    let window = (1.0 - (dist_cells / 12.0).powi(4)).powi(2);
    let expect_2k = rho / std::f32::consts::PI * (2_000.0 / (d_m * d_m)) * window * ev100_to_exposure(EV100);
    eprintln!(
        "issue 108 physical: off {off:.5}, 1000 cd {white_1k:.5}, 2000 cd {white_2k:.5} (analytic {expect_2k:.5}), \
         default {default_on:?}, red {red:?}"
    );
    assert!(off < 0.02 * white_1k, "no other light in the corridor ({off})");
    assert!(
        ((white_2k - off) / (white_1k - off) - 2.0).abs() < 0.04,
        "the wall's luminance must follow candela linearly ({white_1k} -> {white_2k})"
    );
    assert!((white_2k / expect_2k - 1.0).abs() < 0.2, "2,000 cd at 4 m must be about {expect_2k} here, got {white_2k}");
    // The default is the 2,000 cd torch in its warm white: not the old 94,365 cd.
    assert_eq!(DEFAULT_FLASHLIGHT_CANDELA, 2_000.0);
    let warm = luma([1.0, 0.94, 0.82]);
    assert!(
        (luma(default_on) / (white_2k * warm) - 1.0).abs() < 0.05,
        "default headlamp {default_on:?} vs 2,000 cd white {white_2k}"
    );
    assert!((default_on[2] / default_on[0] - 0.82).abs() < 0.03, "warm white keeps its colour: {default_on:?}");
    assert!(red[0] > 0.5 * white_2k, "a red beam lights the wall red: {red:?}");
    assert!(red[1] < 0.02 * red[0] && red[2] < 0.02 * red[0], "and adds no green or blue: {red:?}");

    // Stylised shading: strength is `intensity`, candela is ignored, colour is followed.
    let styl_a = render(ShadingModel::Stylised, on(100.0, [1.0, 0.94, 0.82]));
    let styl_b = render(ShadingModel::Stylised, on(100_000.0, [1.0, 0.94, 0.82]));
    let styl_red = render(ShadingModel::Stylised, on(2_000.0, [1.0, 0.0, 0.0]));
    let styl_dim =
        render(ShadingModel::Stylised, FlashlightState { enabled: true, intensity: 1.1, ..FlashlightState::default() });
    eprintln!("issue 108 stylised: {styl_a:?} / {styl_b:?}, red {styl_red:?}, half intensity {styl_dim:?}");
    assert!(luma(styl_a) > 0.01);
    assert_eq!(styl_a, styl_b, "stylised shading does not read candela");
    assert!(luma(styl_dim) < 0.75 * luma(styl_a), "stylised shading follows intensity");
    assert!(styl_red[1] < 0.5 * styl_a[1] && styl_red[2] < 0.5 * styl_a[2], "stylised colour: {styl_red:?}");
}
