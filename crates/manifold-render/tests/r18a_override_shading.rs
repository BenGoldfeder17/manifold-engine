//! R18a: override image upright orientation (both models), physical true tangent frame at full
//! strength (floor + wall + OpenGL vs DirectX convention), stylised legacy frame control, and
//! physical ORM occlusion decoupled from albedo.

use manifold_assets::{AssetRegistry, AtlasImage, MaterialOverride, NormalConvention};
use manifold_core::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{LevelMeta, SkySettings, World};
use manifold_render::test_support::{
    gpu_context_or_skip, manual_exposure, physical_context_or_skip, read_resolved_linear, render_frames, renderer_for,
};
use manifold_render::{
    DebugView, EV100_UNITY, FrameScene, GpuContext, QualityPreset, RayQuality, RenderConfig, ShadingModel, UpscaleMode,
};

const W: u32 = 256;
const H: u32 = 144;

fn save_shot(name: &str, rgba: &[u8]) {
    let Some(dir) = std::env::var_os("MANIFOLD_R18A_OUT") else {
        return;
    };
    let dir = std::path::PathBuf::from(dir);
    std::fs::create_dir_all(&dir).unwrap();
    let img = AtlasImage { width: W, height: H, rgba: rgba.to_vec() };
    std::fs::write(dir.join(name), img.encode_png().unwrap()).unwrap();
}

fn project(cam: &Camera, p: [f32; 3]) -> Option<(u32, u32)> {
    let (f, r, u) = cam.basis();
    let v = [p[0] - cam.pos[0], p[1] - cam.pos[1], p[2] - cam.pos[2]];
    let dot = |a: [f32; 3]| a[0] * v[0] + a[1] * v[1] + a[2] * v[2];
    let z = dot(f);
    if z <= 1e-3 {
        return None;
    }
    let t = (cam.fov_y * 0.5).tan();
    let aspect = W as f32 / H as f32;
    let (nx, ny) = (dot(r) / (z * t * aspect), dot(u) / (z * t));
    let (x, y) = ((nx + 1.0) * 0.5 * W as f32, (1.0 - ny) * 0.5 * H as f32);
    ((0.0..W as f32).contains(&x) && (0.0..H as f32).contains(&y)).then_some((x as u32, y as u32))
}

fn solid_img(w: u32, h: u32, rgba: [u8; 4]) -> AtlasImage {
    AtlasImage { width: w, height: h, rgba: rgba.repeat((w * h) as usize) }
}

fn top_left_red_image() -> AtlasImage {
    let mut rgba = vec![0u8; 16 * 16 * 4];
    for y in 0..16usize {
        for x in 0..16usize {
            let o = (y * 16 + x) * 4;
            let px = if x < 8 && y < 8 { [230u8, 25, 25, 255] } else { [25u8, 45, 230, 255] };
            rgba[o..o + 4].copy_from_slice(&px);
        }
    }
    AtlasImage { width: 16, height: 16, rgba }
}

#[allow(clippy::too_many_arguments)]
fn render_override_rgba(
    ctx: &GpuContext,
    world: &World,
    reg: &AssetRegistry,
    camera: Camera,
    shading: ShadingModel,
    debug_view: DebugView,
    sky: SkySettings,
    ev100: f32,
) -> (Vec<u8>, Vec<[f32; 4]>) {
    let cfg = RenderConfig {
        shading,
        quality: RayQuality::Low,
        upscale_mode: UpscaleMode::Bilinear,
        quality_preset: QualityPreset::NativeAA,
        output_size: (W, H),
        debug_view,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(ctx, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(world, &LightBake::flat(world.len(), 0.0)));
    r.upload_material_overrides(&ctx.device, &ctx.queue, reg);
    let post = manual_exposure(ev100);
    let rgba = render_frames(ctx, &mut r, 4, |_| FrameScene {
        world: Some(world),
        camera,
        sky,
        fog_density: 0.0,
        post,
        reset_history: true,
        ..FrameScene::default()
    });
    let lin = read_resolved_linear(ctx, &r);
    (rgba, lin)
}

fn dominant_is_red(rgba: &[u8], x: u32, y: u32) -> bool {
    let i = ((y * W + x) * 4) as usize;
    rgba[i] > rgba[i + 2]
}

#[test]
fn upright_images_read_correctly() {
    let Some(ctx) = physical_context_or_skip("upright_images_read_correctly") else { return };

    let mut b = WorldBuilder::new();
    let patch = b.euclidean_room(1, 1, 0.0, 1.0, mat::CONCRETE, mat::CONCRETE, mat::CEIL_TILE, false, 0);
    let world = b.finish(LevelMeta { fog_density: 0.0, ..LevelMeta::default() });
    let cell = patch.at(0, 0);

    let cam_floor =
        Camera { cell, pos: [0.5, 0.5, 0.95], yaw: std::f32::consts::FRAC_PI_2, pitch: -1.45, ..Camera::default() };
    let cam_wall = Camera { cell, pos: [0.05, 0.5, 0.5], yaw: 0.0, pitch: 0.0, ..Camera::default() };

    let floor_pts = [
        ("NW", [0.25, 0.75, 0.0]),
        ("NE", [0.75, 0.75, 0.0]),
        ("SW", [0.25, 0.25, 0.0]),
        ("SE", [0.75, 0.25, 0.0]),
    ];
    let wall_pts = [
        ("UL", [1.0, 0.75, 0.75]),
        ("UR", [1.0, 0.25, 0.75]),
        ("LL", [1.0, 0.75, 0.25]),
        ("LR", [1.0, 0.25, 0.25]),
    ];

    for shading in [ShadingModel::Stylised, ShadingModel::Physical] {
        for upright in [false, true] {
            let mut reg = AssetRegistry::builtin_starter();
            let mut o = MaterialOverride::new(top_left_red_image());
            o.image_upright = upright;
            reg.set_material_override(mat::CONCRETE, o).unwrap();

            let (rgba_f, _) = render_override_rgba(
                &ctx,
                &world,
                &reg,
                cam_floor,
                shading,
                DebugView::Albedo,
                SkySettings::default(),
                EV100_UNITY,
            );
            let (rgba_w, _) = render_override_rgba(
                &ctx,
                &world,
                &reg,
                cam_wall,
                shading,
                DebugView::Albedo,
                SkySettings::default(),
                EV100_UNITY,
            );
            if shading == ShadingModel::Physical {
                let tag = if upright { "upright" } else { "legacy" };
                save_shot(&format!("r18a_floor_{tag}.png"), &rgba_f);
                save_shot(&format!("r18a_wall_{tag}.png"), &rgba_w);
            }

            let expected_floor = if upright { "NW" } else { "SW" };
            for &(name, p) in &floor_pts {
                let (x, y) = project(&cam_floor, p).expect("floor quarter in view");
                let red = dominant_is_red(&rgba_f, x, y);
                assert_eq!(
                    red,
                    name == expected_floor,
                    "{shading:?} upright={upright} floor {name} at ({x},{y}): red={red}"
                );
            }

            let expected_wall = if upright { "UL" } else { "LR" };
            for &(name, p) in &wall_pts {
                let (x, y) = project(&cam_wall, p).expect("wall quarter in view");
                let red = dominant_is_red(&rgba_w, x, y);
                assert_eq!(
                    red,
                    name == expected_wall,
                    "{shading:?} upright={upright} wall {name} at ({x},{y}): red={red}"
                );
            }
        }
    }
}

fn sun_only_sky(dir: [f32; 3]) -> SkySettings {
    SkySettings {
        enabled: true,
        sun_dir: dir,
        sun_color: [1.0, 1.0, 1.0],
        sun_intensity: 2.0,
        zenith_color: [0.0, 0.0, 0.0],
        horizon_color: [0.0, 0.0, 0.0],
        ..SkySettings::default()
    }
}

fn mean_luma_rect(lin: &[[f32; 4]], x0: u32, x1: u32, y0: u32, y1: u32) -> f64 {
    let mut sum = 0.0f64;
    let mut n = 0usize;
    for y in y0..y1 {
        for x in x0..x1 {
            let c = lin[(y * W + x) as usize];
            sum += 0.2126 * c[0] as f64 + 0.7152 * c[1] as f64 + 0.0722 * c[2] as f64;
            n += 1;
        }
    }
    sum / n.max(1) as f64
}

fn courtyard_open() -> (World, u32) {
    let mut b = WorldBuilder::new();
    let patch = b.euclidean_room(3, 3, 0.0, 3.0, mat::CONCRETE, mat::CONCRETE, mat::SKY, true, 0);
    b.open_boundary(&patch);
    let world = b.finish(LevelMeta { fog_density: 0.0, ..LevelMeta::default() });
    (world, patch.at(1, 1))
}

#[test]
fn normal_map_follows_u_at_full_strength() {
    let Some(ctx) = physical_context_or_skip("normal_map_follows_u_at_full_strength") else { return };
    let (world, center) = courtyard_open();
    let cam = Camera { cell: center, pos: [0.5, 0.5, 1.2], yaw: 0.0, pitch: -1.45, ..Camera::default() };

    let el = 40.0_f32.to_radians();
    let (se, ce) = el.sin_cos();
    let sun_e = [ce, 0.0, se];
    let sun_w = [-ce, 0.0, se];
    let sun_n = [0.0, ce, se];
    let sun_s = [0.0, -ce, se];
    let sun_below = [ce, 0.0, -0.5];

    // 1. Red map: (0.342, 0, 0.940) -> bytes (171, 128, 247), tilts 20 deg toward +u (+X).
    let mut reg_red = AssetRegistry::builtin_starter();
    let mut o_red = MaterialOverride::new(solid_img(8, 8, [128, 128, 128, 255]));
    o_red.normal = Some(solid_img(8, 8, [171, 128, 247, 255]));
    o_red.orm = Some(solid_img(8, 8, [255, 255, 0, 0]));
    reg_red.set_material_override(mat::CONCRETE, o_red).unwrap();

    let (rgba_e, lin_e) = render_override_rgba(
        &ctx,
        &world,
        &reg_red,
        cam,
        ShadingModel::Physical,
        DebugView::None,
        sun_only_sky(sun_e),
        EV100_UNITY,
    );
    let (rgba_w, lin_w) = render_override_rgba(
        &ctx,
        &world,
        &reg_red,
        cam,
        ShadingModel::Physical,
        DebugView::None,
        sun_only_sky(sun_w),
        EV100_UNITY,
    );
    let (_, lin_dark) = render_override_rgba(
        &ctx,
        &world,
        &reg_red,
        cam,
        ShadingModel::Physical,
        DebugView::None,
        sun_only_sky(sun_below),
        EV100_UNITY,
    );
    save_shot("r18a_floor_red_east.png", &rgba_e);
    save_shot("r18a_floor_red_west.png", &rgba_w);

    let l_e = mean_luma_rect(&lin_e, 96, 160, 48, 96);
    let l_w = mean_luma_rect(&lin_w, 96, 160, 48, 96);
    let l_dark = mean_luma_rect(&lin_dark, 96, 160, 48, 96);
    println!(
        "R18a floor red map (physical): L_e={l_e:.5}, L_w={l_w:.5}, ratio={:.3}, dark/L_e={:.4}",
        l_e / l_w.max(1e-9),
        l_dark / l_e.max(1e-9)
    );
    assert!(l_dark < l_e * 0.02, "black sky fill leaked: dark={l_dark:.5} vs lit={l_e:.5}");
    assert!(l_e / l_w > 2.0, "expected full-strength L_e/L_w > 2.0, got {:.3} (L_e={l_e}, L_w={l_w})", l_e / l_w);

    // 2. Green map: (0, 0.342, 0.940) -> bytes (128, 171, 247).
    //    DirectX default -> tilts toward +v (+Y = north): L_n / L_s > 2.0.
    //    OpenGL -> tilts toward -v (-Y = south): L_s / L_n > 2.0.
    for conv in [NormalConvention::DirectX, NormalConvention::OpenGl] {
        let mut reg_g = AssetRegistry::builtin_starter();
        let mut o_g = MaterialOverride::new(solid_img(8, 8, [128, 128, 128, 255]));
        o_g.normal = Some(solid_img(8, 8, [128, 171, 247, 255]));
        o_g.orm = Some(solid_img(8, 8, [255, 255, 0, 0]));
        o_g.normal_convention = conv;
        reg_g.set_material_override(mat::CONCRETE, o_g).unwrap();

        let (_, lin_n) = render_override_rgba(
            &ctx,
            &world,
            &reg_g,
            cam,
            ShadingModel::Physical,
            DebugView::None,
            sun_only_sky(sun_n),
            EV100_UNITY,
        );
        let (_, lin_s) = render_override_rgba(
            &ctx,
            &world,
            &reg_g,
            cam,
            ShadingModel::Physical,
            DebugView::None,
            sun_only_sky(sun_s),
            EV100_UNITY,
        );
        let l_n = mean_luma_rect(&lin_n, 96, 160, 48, 96);
        let l_s = mean_luma_rect(&lin_s, 96, 160, 48, 96);
        println!("R18a floor green map ({conv:?}): L_n={l_n:.5}, L_s={l_s:.5}, L_n/L_s={:.3}", l_n / l_s.max(1e-9));
        match conv {
            NormalConvention::DirectX => {
                assert!(l_n / l_s > 2.0, "DirectX expected L_n/L_s > 2.0, got {:.3}", l_n / l_s);
            }
            NormalConvention::OpenGl => {
                assert!(l_s / l_n > 2.0, "OpenGL expected L_s/L_n > 2.0, got {:.3}", l_s / l_n);
            }
        }
    }
}

#[test]
fn legacy_frame_kept_in_stylised() {
    let Some(ctx) = gpu_context_or_skip("legacy_frame_kept_in_stylised") else { return };
    let (world, center) = courtyard_open();
    let cam = Camera { cell: center, pos: [0.5, 0.5, 1.2], yaw: 0.0, pitch: -1.45, ..Camera::default() };

    let el = 40.0_f32.to_radians();
    let (se, ce) = el.sin_cos();

    let mut reg_red = AssetRegistry::builtin_starter();
    let mut o_red = MaterialOverride::new(solid_img(8, 8, [128, 128, 128, 255]));
    o_red.normal = Some(solid_img(8, 8, [171, 128, 247, 255]));
    o_red.orm = Some(solid_img(8, 8, [255, 255, 0, 0]));
    reg_red.set_material_override(mat::CONCRETE, o_red).unwrap();

    let (_, lin_e) = render_override_rgba(
        &ctx,
        &world,
        &reg_red,
        cam,
        ShadingModel::Stylised,
        DebugView::None,
        sun_only_sky([ce, 0.0, se]),
        EV100_UNITY,
    );
    let (_, lin_w) = render_override_rgba(
        &ctx,
        &world,
        &reg_red,
        cam,
        ShadingModel::Stylised,
        DebugView::None,
        sun_only_sky([-ce, 0.0, se]),
        EV100_UNITY,
    );
    let l_e = mean_luma_rect(&lin_e, 96, 160, 48, 96);
    let l_w = mean_luma_rect(&lin_w, 96, 160, 48, 96);
    let ratio = l_e / l_w.max(1e-9);
    println!("R18a floor red map (stylised control): L_e={l_e:.5}, L_w={l_w:.5}, ratio={ratio:.4}");
    assert!((ratio - 1.0).abs() < 0.1, "stylised frame changed: L_e/L_w = {ratio:.4}");
}

#[test]
fn occlusion_leaves_albedo_in_physical() {
    let Some(ctx) = physical_context_or_skip("occlusion_leaves_albedo_in_physical") else { return };

    let mut b = WorldBuilder::new();
    let patch = b.euclidean_room(1, 1, 0.0, 1.0, mat::CONCRETE, mat::CONCRETE, mat::CEIL_TILE, false, 0);
    let world = b.finish(LevelMeta { fog_density: 0.0, ..LevelMeta::default() });
    let cell = patch.at(0, 0);

    // ORM: left half (u < 0.5) occlusion 0, right half (u >= 0.5) occlusion 255; rough 200, metallic 0.
    let mut orm_rgba = vec![0u8; 16 * 16 * 4];
    for y in 0..16usize {
        for x in 0..16usize {
            let o = (y * 16 + x) * 4;
            let ao = if x < 8 { 0u8 } else { 255u8 };
            orm_rgba[o..o + 4].copy_from_slice(&[ao, 200, 0, 0]);
        }
    }
    let mut reg = AssetRegistry::builtin_starter();
    let mut o = MaterialOverride::new(solid_img(16, 16, [180, 180, 180, 255]));
    o.orm = Some(AtlasImage { width: 16, height: 16, rgba: orm_rgba });
    reg.set_material_override(mat::CONCRETE, o).unwrap();

    // Look down at floor with north up so x < 0.5 is left half of image, x > 0.5 is right half.
    let cam =
        Camera { cell, pos: [0.5, 0.5, 0.95], yaw: std::f32::consts::FRAC_PI_2, pitch: -1.45, ..Camera::default() };
    let mean_rgb = |rgba: &[u8], pts: &[[f32; 3]]| -> f64 {
        let mut sum = 0.0f64;
        for &p in pts {
            let (x, y) = project(&cam, p).expect("point in view");
            let i = ((y * W + x) * 4) as usize;
            sum += (rgba[i] as f64 + rgba[i + 1] as f64 + rgba[i + 2] as f64) / 3.0;
        }
        sum / pts.len() as f64
    };
    let left_pts = [[0.20, 0.35, 0.0], [0.25, 0.50, 0.0], [0.30, 0.65, 0.0]];
    let right_pts = [[0.70, 0.35, 0.0], [0.75, 0.50, 0.0], [0.80, 0.65, 0.0]];

    let (phys_rgba, _) = render_override_rgba(
        &ctx,
        &world,
        &reg,
        cam,
        ShadingModel::Physical,
        DebugView::Albedo,
        SkySettings::default(),
        EV100_UNITY,
    );
    let p_l = mean_rgb(&phys_rgba, &left_pts);
    let p_r = mean_rgb(&phys_rgba, &right_pts);
    println!("R18a occlusion albedo (physical): left={p_l:.2}, right={p_r:.2}");
    assert!((p_l - p_r).abs() <= 2.0, "physical albedo affected by ORM occlusion: left={p_l:.2} vs right={p_r:.2}");

    let (styl_rgba, _) = render_override_rgba(
        &ctx,
        &world,
        &reg,
        cam,
        ShadingModel::Stylised,
        DebugView::Albedo,
        SkySettings::default(),
        EV100_UNITY,
    );
    let s_l = mean_rgb(&styl_rgba, &left_pts);
    let s_r = mean_rgb(&styl_rgba, &right_pts);
    let ratio = s_l / s_r.max(1e-6);
    println!("R18a occlusion albedo (stylised): left={s_l:.2}, right={s_r:.2}, ratio={ratio:.3}");
    assert!((0.55..=0.65).contains(&ratio), "stylised occlusion albedo ratio expected in 0.55..0.65, got {ratio:.3}");
}

#[test]
fn wall_frame_follows_the_edge() {
    let Some(ctx) = physical_context_or_skip("wall_frame_follows_the_edge") else { return };

    // 3x3 open-sky courtyard WITHOUT open_boundary so the east wall exists, lid at 1.4.
    let mut b = WorldBuilder::new();
    let patch = b.euclidean_room(3, 3, 0.0, 1.4, mat::CONCRETE, mat::CONCRETE, mat::SKY, true, 0);
    let world = b.finish(LevelMeta { fog_density: 0.0, ..LevelMeta::default() });
    let east_mid = patch.at(2, 1);

    let mut reg = AssetRegistry::builtin_starter();
    let mut o = MaterialOverride::new(solid_img(8, 8, [128, 128, 128, 255]));
    o.normal = Some(solid_img(8, 8, [171, 128, 247, 255]));
    o.orm = Some(solid_img(8, 8, [255, 255, 0, 0]));
    reg.set_material_override(mat::CONCRETE, o).unwrap();

    // Camera inside the east-middle cell facing its east wall (normal -X, u along +Y).
    let cam = Camera { cell: east_mid, pos: [0.15, 0.5, 0.5], yaw: 0.0, pitch: 0.0, ..Camera::default() };

    // Sun from the west turned 30 deg north vs 30 deg south, elevation 35 deg.
    let el = 35.0_f32.to_radians();
    let az = 30.0_f32.to_radians();
    let (se, ce) = el.sin_cos();
    let (sa, ca) = az.sin_cos();
    let sun_wn = [-ce * ca, ce * sa, se];
    let sun_ws = [-ce * ca, -ce * sa, se];
    let sun_below = [-ce, 0.0, -0.5];

    let (_, lin_wn) = render_override_rgba(
        &ctx,
        &world,
        &reg,
        cam,
        ShadingModel::Physical,
        DebugView::None,
        sun_only_sky(sun_wn),
        EV100_UNITY,
    );
    let (_, lin_ws) = render_override_rgba(
        &ctx,
        &world,
        &reg,
        cam,
        ShadingModel::Physical,
        DebugView::None,
        sun_only_sky(sun_ws),
        EV100_UNITY,
    );
    let (_, lin_dark) = render_override_rgba(
        &ctx,
        &world,
        &reg,
        cam,
        ShadingModel::Physical,
        DebugView::None,
        sun_only_sky(sun_below),
        EV100_UNITY,
    );

    // Measure centre patch of the east wall (z in 0.3..0.7).
    let (x0, y1) = project(&cam, [1.0, 0.65, 0.30]).expect("wall patch bl");
    let (x1, y0) = project(&cam, [1.0, 0.35, 0.70]).expect("wall patch tr");
    let (lx0, lx1) = (x0.min(x1), x0.max(x1));
    let (ly0, ly1) = (y0.min(y1), y0.max(y1));
    let l_wn = mean_luma_rect(&lin_wn, lx0, lx1, ly0, ly1);
    let l_ws = mean_luma_rect(&lin_ws, lx0, lx1, ly0, ly1);
    let l_dark = mean_luma_rect(&lin_dark, lx0, lx1, ly0, ly1);
    let ratio = l_wn / l_ws.max(1e-9);
    println!(
        "R18a east wall red map (physical): L_wn={l_wn:.5}, L_ws={l_ws:.5}, ratio={ratio:.3}, dark/L_wn={:.4}",
        l_dark / l_wn.max(1e-9)
    );
    assert!(l_dark < l_wn * 0.02, "wall patch appears shadowed or sky leaked: dark={l_dark:.5} vs lit={l_wn:.5}");
    assert!(ratio > 1.3, "expected north-turned sun brighter on east wall (ratio > 1.3), got {ratio:.3}");
}
