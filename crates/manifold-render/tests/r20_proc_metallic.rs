//! R20: physical procedural cell metallic table parity with `builtin_material_defs()` and GPU check
//! that procedural glass reads as a dielectric (authored metallic 0.10 vs legacy gloss-guessed 0.70).

use manifold_core::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{LevelMeta, SkySettings, World};
use manifold_render::test_support::{
    manual_exposure, physical_context_or_skip, read_resolved_linear, render_frames, renderer_for,
};
use manifold_render::{
    DebugView, EV100_UNITY, FrameScene, GpuContext, QualityPreset, RayQuality, RenderConfig, ShadingModel, UpscaleMode,
};

const W: u32 = 256;
const H: u32 = 144;

const BEGIN_MARKER: &str = "// BEGIN generated: cell_proc_metallic";
const END_MARKER: &str = "// END generated: cell_proc_metallic";

#[test]
fn committed_table_matches_the_material_defs() {
    let expected = manifold_assets::materials::cell_proc_metallic_wgsl();
    let src = include_str!("../src/light_cell_phys.wgsl").replace("\r\n", "\n");
    let start = src.find(BEGIN_MARKER).unwrap_or_else(|| {
        panic!("missing '{BEGIN_MARKER}' in light_cell_phys.wgsl; paste this block:\n\n{expected}\n")
    });
    let end = src[start..]
        .find(END_MARKER)
        .unwrap_or_else(|| panic!("missing '{END_MARKER}' in light_cell_phys.wgsl; paste this block:\n\n{expected}\n"));
    let committed = &src[start..start + end + END_MARKER.len()];
    assert_eq!(
        committed, expected,
        "light_cell_phys.wgsl cell_proc_metallic table is out of date; paste this block:\n\n{expected}\n"
    );
}

fn build_floor_courtyard(floor_mat: u8) -> (World, u32, u32) {
    let mut b = WorldBuilder::new();
    let patch = b.euclidean_room(3, 3, 0.0, 3.0, floor_mat, mat::CONCRETE, mat::SKY, true, 0);
    b.open_boundary(&patch);
    let world = b.finish(LevelMeta { fog_density: 0.0, ..LevelMeta::default() });
    (world, patch.at(0, 1), patch.at(1, 1))
}

fn mean_cell_floor_luma(ctx: &GpuContext, world: &World, cam: Camera, target_cell: u32, shading: ShadingModel) -> f64 {
    let el = 35.0_f32.to_radians();
    let (se, ce) = el.sin_cos();
    // Sun behind the camera (camera looks East +X; sun comes from West -X at 35 deg elevation)
    // with black zenith and horizon so mirror reflection of the sky contributes zero.
    let sky = SkySettings {
        enabled: true,
        sun_dir: [-ce, 0.0, se],
        sun_color: [1.0, 1.0, 1.0],
        sun_intensity: 2.0,
        zenith_color: [0.0, 0.0, 0.0],
        horizon_color: [0.0, 0.0, 0.0],
        ..SkySettings::default()
    };
    let cfg = RenderConfig {
        shading,
        quality: RayQuality::Low,
        upscale_mode: UpscaleMode::Bilinear,
        quality_preset: QualityPreset::NativeAA,
        output_size: (W, H),
        debug_view: DebugView::None,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(ctx, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(world, &LightBake::flat(world.len(), 0.0)));
    let post = manual_exposure(EV100_UNITY);
    let _ = render_frames(ctx, &mut r, 4, |_| FrameScene {
        world: Some(world),
        camera: cam,
        sky,
        fog_density: 0.0,
        post,
        reset_history: true,
        ..FrameScene::default()
    });
    let lin = read_resolved_linear(ctx, &r);
    let gb = r.read_gbuffer(&ctx.device, &ctx.queue).unwrap();
    let mut sum = 0.0f64;
    let mut count = 0usize;
    for y in 0..H {
        for x in 0..W {
            let g = gb.at(x, y);
            if g.cell == target_cell && g.surf == manifold_render::GBufferSample::SURF_FLOOR {
                let c = lin[(y * W + x) as usize];
                sum += 0.2126 * c[0] as f64 + 0.7152 * c[1] as f64 + 0.0722 * c[2] as f64;
                count += 1;
            }
        }
    }
    assert!(count >= 400, "centre cell floor covered too few pixels: {count}");
    sum / count as f64
}

#[test]
fn glass_reads_as_a_dielectric_in_physical() {
    let Some(ctx) = physical_context_or_skip("glass_reads_as_a_dielectric_in_physical") else { return };
    let (w_glass, cam_cell_g, center_g) = build_floor_courtyard(mat::GLASS_PANEL);
    let (w_conc, cam_cell_c, center_c) = build_floor_courtyard(mat::CONCRETE);

    // Camera at eye height in west-middle cell looking east and down at the centre cell's floor,
    // away from the west sun's specular reflection direction.
    let cam_g = Camera { cell: cam_cell_g, pos: [0.6, 0.5, 0.82], yaw: 0.0, pitch: -0.72, ..Camera::default() };
    let cam_c = Camera { cell: cam_cell_c, ..cam_g };

    let l_glass_phys = mean_cell_floor_luma(&ctx, &w_glass, cam_g, center_g, ShadingModel::Physical);
    let l_conc_phys = mean_cell_floor_luma(&ctx, &w_conc, cam_c, center_c, ShadingModel::Physical);
    let l_glass_styl = mean_cell_floor_luma(&ctx, &w_glass, cam_g, center_g, ShadingModel::Stylised);
    let l_conc_styl = mean_cell_floor_luma(&ctx, &w_conc, cam_c, center_c, ShadingModel::Stylised);

    let r_phys = l_glass_phys / l_conc_phys.max(1e-9);
    let r_styl = l_glass_styl / l_conc_styl.max(1e-9);
    let double_ratio = r_phys / r_styl.max(1e-9);
    println!(
        "R20 glass dielectric check: L(glass,phys)={l_glass_phys:.5}, L(conc,phys)={l_conc_phys:.5}, \
         L(glass,styl)={l_glass_styl:.5}, L(conc,styl)={l_conc_styl:.5}, \
         r_phys={r_phys:.3}, r_styl={r_styl:.3}, double_ratio={double_ratio:.3}"
    );
    assert!(
        double_ratio > 1.5,
        "expected glass/concrete physical-to-stylised double ratio > 1.5, got {double_ratio:.3}"
    );
}
