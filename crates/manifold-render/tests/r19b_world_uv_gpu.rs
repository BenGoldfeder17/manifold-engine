//! R19b: world-continuous override UVs, rotated seam continuity, macro variation, rotated physical
//! tangent frames, and level wall courses over sloped floors.

use manifold_assets::{AssetRegistry, AtlasImage, MaterialOverride};
use manifold_core::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{EdgeKind, LevelMeta, SkySettings, UvOrigin, World};
use manifold_render::test_support::{
    gpu_context_or_skip, manual_exposure, physical_context_or_skip, read_resolved_linear, render_frames, renderer_for,
};
use manifold_render::{
    DebugView, EV100_UNITY, FrameScene, GpuContext, QualityPreset, RayQuality, RenderConfig, ShadingModel, UpscaleMode,
};
use std::path::PathBuf;

const W: u32 = 256;
const H: u32 = 144;

fn save_shot(name: &str, rgba: &[u8]) {
    let dir = std::env::var_os("MANIFOLD_R19B_OUT")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../out"));
    if std::fs::create_dir_all(&dir).is_ok() {
        let img = AtlasImage { width: W, height: H, rgba: rgba.to_vec() };
        if let Ok(png) = img.encode_png() {
            let _ = std::fs::write(dir.join(name), png);
        }
    }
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

fn ramp_red_img() -> AtlasImage {
    let mut rgba = vec![0u8; 64 * 64 * 4];
    for r in 0..64usize {
        for c in 0..64usize {
            let o = (r * 64 + c) * 4;
            rgba[o..o + 4].copy_from_slice(&[(c * 4) as u8, 128, 0, 255]);
        }
    }
    AtlasImage { width: 64, height: 64, rgba }
}

fn ramp_rg_img() -> AtlasImage {
    let mut rgba = vec![0u8; 64 * 64 * 4];
    for r in 0..64usize {
        for c in 0..64usize {
            let o = (r * 64 + c) * 4;
            rgba[o..o + 4].copy_from_slice(&[(c * 4) as u8, (r * 4) as u8, 0, 255]);
        }
    }
    AtlasImage { width: 64, height: 64, rgba }
}

fn striped_wall_img() -> AtlasImage {
    let mut rgba = vec![0u8; 64 * 64 * 4];
    for r in 0..64usize {
        let band = (r / 8) % 2 == 0;
        let px = if band { [230u8, 220, 200, 255] } else { [50u8, 55, 70, 255] };
        for c in 0..64usize {
            let o = (r * 64 + c) * 4;
            rgba[o..o + 4].copy_from_slice(&px);
        }
    }
    AtlasImage { width: 64, height: 64, rgba }
}

#[allow(clippy::too_many_arguments)]
fn render_scene(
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

fn px_rgb(rgba: &[u8], x: u32, y: u32) -> [u8; 3] {
    let i = ((y * W + x) * 4) as usize;
    [rgba[i], rgba[i + 1], rgba[i + 2]]
}

#[test]
fn world_uv_is_continuous_across_cells() {
    let Some(ctx) = physical_context_or_skip("world_uv_is_continuous_across_cells") else { return };

    let mut b = WorldBuilder::new();
    let patch = b.euclidean_room(2, 1, 0.0, 2.0, mat::CONCRETE, mat::CONCRETE, mat::CEIL_TILE, false, 0);
    b.set_uv_origin(&patch, UvOrigin::ZERO).unwrap();
    let world = b.finish(LevelMeta { fog_density: 0.0, ..LevelMeta::default() });

    // Camera right above the shared x=1 edge of cell (0,0), north up (right = +x).
    let cam = Camera {
        cell: patch.at(0, 0),
        pos: [0.99, 0.5, 1.2],
        yaw: std::f32::consts::FRAC_PI_2,
        pitch: -1.55,
        ..Camera::default()
    };
    let (ex, ey) = project(&cam, [1.0, 0.5, 0.0]).expect("shared edge in view");
    assert!(ex >= 4 && ex + 4 < W, "projected edge too close to border: x={ex}");

    for shading in [ShadingModel::Stylised, ShadingModel::Physical] {
        // World UV enabled, scale = 2: ramp spans 0..1 across both cells, 128 at the seam.
        let mut reg_w = AssetRegistry::builtin_starter();
        let mut ow = MaterialOverride::new(ramp_red_img());
        ow.world_uv = true;
        ow.scale = 2.0;
        reg_w.set_material_override(mat::CONCRETE, ow).unwrap();

        let (rgba_w, _) =
            render_scene(&ctx, &world, &reg_w, cam, shading, DebugView::Albedo, SkySettings::default(), EV100_UNITY);
        let left_r = px_rgb(&rgba_w, ex - 2, ey)[0] as i32;
        let right_r = px_rgb(&rgba_w, ex + 2, ey)[0] as i32;
        println!("R19b world_uv ({shading:?}): edge=({ex},{ey}), left_r={left_r}, right_r={right_r}");
        assert!(
            (left_r - right_r).abs() <= 10,
            "{shading:?}: world_uv seam jump too large: left={left_r}, right={right_r}"
        );
        assert!(
            (left_r - 128).abs() <= 10 && (right_r - 128).abs() <= 10,
            "{shading:?}: expected ~128 across seam, got left={left_r}, right={right_r}"
        );

        // Control: world_uv = false, scale = 1 -> ramp restarts from 252 to 0 at the shared edge.
        let mut reg_l = AssetRegistry::builtin_starter();
        let ol = MaterialOverride::new(ramp_red_img());
        reg_l.set_material_override(mat::CONCRETE, ol).unwrap();

        let (rgba_l, _) =
            render_scene(&ctx, &world, &reg_l, cam, shading, DebugView::Albedo, SkySettings::default(), EV100_UNITY);
        let cl = px_rgb(&rgba_l, ex - 2, ey)[0] as i32;
        let cr = px_rgb(&rgba_l, ex + 2, ey)[0] as i32;
        println!("R19b control ({shading:?}): left_r={cl}, right_r={cr}, diff={}", (cl - cr).abs());
        assert!((cl - cr).abs() > 150, "{shading:?}: control expected ramp restart (> 150), got left={cl}, right={cr}");
    }
}

#[test]
fn turned_seam_continues_the_texture() {
    let Some(ctx) = gpu_context_or_skip("turned_seam_continues_the_texture") else { return };

    let build = |matched: bool| -> (World, u32) {
        let mut b = WorldBuilder::new();
        let a = b.euclidean_room(1, 1, 0.0, 2.0, mat::CONCRETE, mat::CONCRETE, mat::CEIL_TILE, false, 0);
        let p_b = b.euclidean_room(1, 1, 0.0, 2.0, mat::CONCRETE, mat::CONCRETE, mat::CEIL_TILE, false, 0);
        b.set_uv_origin(&a, UvOrigin::ZERO).unwrap();
        b.seam(&a, 0, 0, &p_b, 3, 0, 1, EdgeKind::Open, false, 0.0);
        if matched {
            b.match_uv_origin(a.at(0, 0), 0, &p_b).unwrap();
        } else {
            b.set_uv_origin(&p_b, UvOrigin { x: 1, ..UvOrigin::ZERO }).unwrap();
        }
        (b.finish(LevelMeta { fog_density: 0.0, ..LevelMeta::default() }), a.at(0, 0))
    };

    let mut reg = AssetRegistry::builtin_starter();
    let mut o = MaterialOverride::new(ramp_rg_img());
    o.world_uv = true;
    o.scale = 2.0;
    reg.set_material_override(mat::CONCRETE, o).unwrap();

    // Matched seam: red and green match across the rotated portal edge.
    let (w_match, cell_a) = build(true);
    let cam = Camera {
        cell: cell_a,
        pos: [0.98, 0.5, 1.0],
        yaw: std::f32::consts::FRAC_PI_2,
        pitch: -1.55,
        ..Camera::default()
    };
    let (ex, ey) = project(&cam, [1.0, 0.5, 0.0]).expect("portal edge in view");

    let (rgba_m, _) = render_scene(
        &ctx,
        &w_match,
        &reg,
        cam,
        ShadingModel::Stylised,
        DebugView::Albedo,
        SkySettings::default(),
        EV100_UNITY,
    );
    let ml = px_rgb(&rgba_m, ex - 2, ey);
    let mr = px_rgb(&rgba_m, ex + 2, ey);
    println!("R19b turned seam matched: left={ml:?}, right={mr:?}");
    assert!(
        (ml[0] as i32 - mr[0] as i32).abs() <= 12 && (ml[1] as i32 - mr[1] as i32).abs() <= 12,
        "turned seam mismatch: left={ml:?}, right={mr:?}"
    );

    // Control: mismatched origin on B -> at least one channel differs by > 40.
    let (w_ctrl, cell_a2) = build(false);
    let cam2 = Camera { cell: cell_a2, ..cam };
    let (rgba_c, _) = render_scene(
        &ctx,
        &w_ctrl,
        &reg,
        cam2,
        ShadingModel::Stylised,
        DebugView::Albedo,
        SkySettings::default(),
        EV100_UNITY,
    );
    let cl = px_rgb(&rgba_c, ex - 2, ey);
    let cr = px_rgb(&rgba_c, ex + 2, ey);
    let dr = (cl[0] as i32 - cr[0] as i32).abs();
    let dg = (cl[1] as i32 - cr[1] as i32).abs();
    println!("R19b turned seam control: left={cl:?}, right={cr:?}, dr={dr}, dg={dg}");
    assert!(dr > 40 || dg > 40, "control expected > 40 jump across mismatched seam, got dr={dr}, dg={dg}");
}

#[test]
fn macro_varies_slowly() {
    let Some(ctx) = gpu_context_or_skip("macro_varies_slowly") else { return };

    let mut b = WorldBuilder::new();
    let patch = b.euclidean_room(16, 16, 0.0, 16.0, mat::CONCRETE, mat::CONCRETE, mat::CEIL_TILE, true, 0);
    b.set_uv_origin(&patch, UvOrigin::ZERO).unwrap();
    let world = b.finish(LevelMeta { fog_density: 0.0, ..LevelMeta::default() });
    let cam = Camera { cell: patch.at(8, 8), pos: [0.05, 0.05, 14.0], yaw: 0.0, pitch: -1.55, ..Camera::default() };

    let measure_center = |rgba: &[u8]| -> (u8, u8, i32) {
        let x0 = (W - 96) / 2;
        let x1 = x0 + 96;
        let y0 = (H - 96) / 2;
        let y1 = y0 + 96;
        let mut mn = 255u8;
        let mut mx = 0u8;
        let mut max_adj = 0i32;
        for y in y0..y1 {
            for x in x0..x1 {
                let g = px_rgb(rgba, x, y)[1];
                mn = mn.min(g);
                mx = mx.max(g);
                if x + 1 < x1 {
                    let g2 = px_rgb(rgba, x + 1, y)[1];
                    max_adj = max_adj.max((g as i32 - g2 as i32).abs());
                }
            }
        }
        (mn, mx, max_adj)
    };

    // Macro = 1.0
    let mut reg1 = AssetRegistry::builtin_starter();
    let mut o1 = MaterialOverride::new(solid_img(16, 16, [128, 128, 128, 255]));
    o1.world_uv = true;
    o1.scale = 1.0;
    o1.macro_strength = 1.0;
    reg1.set_material_override(mat::CONCRETE, o1).unwrap();

    let (rgba1, _) = render_scene(
        &ctx,
        &world,
        &reg1,
        cam,
        ShadingModel::Stylised,
        DebugView::Albedo,
        SkySettings::default(),
        EV100_UNITY,
    );
    save_shot("r19b_macro.png", &rgba1);
    let (mn1, mx1, adj1) = measure_center(&rgba1);
    let range1 = (mx1 - mn1) as i32;
    println!("R19b macro=1 (origin 0,0): min={mn1}, max={mx1}, range={range1}, max_adj={adj1}");
    assert!(range1 > 8, "expected macro=1 green range > 8, got {range1} (min={mn1}, max={mx1})");
    assert!(adj1 < 4, "expected smooth macro variation (max horizontal diff < 4), got {adj1}");

    // Macro = 0.0
    let mut reg0 = AssetRegistry::builtin_starter();
    let mut o0 = MaterialOverride::new(solid_img(16, 16, [128, 128, 128, 255]));
    o0.world_uv = true;
    o0.scale = 1.0;
    o0.macro_strength = 0.0;
    reg0.set_material_override(mat::CONCRETE, o0).unwrap();

    let (rgba0, _) = render_scene(
        &ctx,
        &world,
        &reg0,
        cam,
        ShadingModel::Stylised,
        DebugView::Albedo,
        SkySettings::default(),
        EV100_UNITY,
    );
    let (mn0, mx0, adj0) = measure_center(&rgba0);
    let range0 = (mx0 - mn0) as i32;
    println!("R19b macro=0: min={mn0}, max={mx0}, range={range0}, max_adj={adj0}");
    assert!(range0 < 3, "expected macro=0 green range < 3, got {range0}");
}

#[test]
fn world_frame_follows_the_turn() {
    let Some(ctx) = physical_context_or_skip("world_frame_follows_the_turn") else { return };

    let mut b = WorldBuilder::new();
    let patch = b.euclidean_room(3, 3, 0.0, 3.0, mat::CONCRETE, mat::CONCRETE, mat::SKY, true, 0);
    b.open_boundary(&patch);
    b.set_uv_origin(&patch, UvOrigin { turn: 1, ..UvOrigin::ZERO }).unwrap();
    let world = b.finish(LevelMeta { fog_density: 0.0, ..LevelMeta::default() });
    let cam = Camera { cell: patch.at(1, 1), pos: [0.5, 0.5, 1.2], yaw: 0.0, pitch: -1.45, ..Camera::default() };

    let mut reg = AssetRegistry::builtin_starter();
    let mut o = MaterialOverride::new(solid_img(8, 8, [128, 128, 128, 255]));
    // 20-deg red ramp normal map: tilts toward +u; with turn=1, +u is chart -Y (south).
    o.normal = Some(solid_img(8, 8, [171, 128, 247, 255]));
    o.orm = Some(solid_img(8, 8, [255, 255, 0, 0]));
    o.world_uv = true;
    o.scale = 1.0;
    reg.set_material_override(mat::CONCRETE, o).unwrap();

    let el = 40.0_f32.to_radians();
    let (se, ce) = el.sin_cos();
    let (_, lin_s) = render_scene(
        &ctx,
        &world,
        &reg,
        cam,
        ShadingModel::Physical,
        DebugView::None,
        sun_only_sky([0.0, -ce, se]),
        EV100_UNITY,
    );
    let (_, lin_n) = render_scene(
        &ctx,
        &world,
        &reg,
        cam,
        ShadingModel::Physical,
        DebugView::None,
        sun_only_sky([0.0, ce, se]),
        EV100_UNITY,
    );
    let (_, lin_e) = render_scene(
        &ctx,
        &world,
        &reg,
        cam,
        ShadingModel::Physical,
        DebugView::None,
        sun_only_sky([ce, 0.0, se]),
        EV100_UNITY,
    );
    let (_, lin_w) = render_scene(
        &ctx,
        &world,
        &reg,
        cam,
        ShadingModel::Physical,
        DebugView::None,
        sun_only_sky([-ce, 0.0, se]),
        EV100_UNITY,
    );

    let l_s = mean_luma_rect(&lin_s, 96, 160, 48, 96);
    let l_n = mean_luma_rect(&lin_n, 96, 160, 48, 96);
    let l_e = mean_luma_rect(&lin_e, 96, 160, 48, 96);
    let l_w = mean_luma_rect(&lin_w, 96, 160, 48, 96);
    let sn = l_s / l_n.max(1e-9);
    let ew = l_e / l_w.max(1e-9);
    println!("R19b turned frame (turn=1): L_s/L_n={sn:.3}, L_e/L_w={ew:.3}");
    assert!(sn > 2.0, "expected L_s/L_n > 2.0 for turn=1 red ramp, got {sn:.3}");
    assert!((ew - 1.0).abs() < 0.15, "expected |L_e/L_w - 1| < 0.15 for turn=1, got {ew:.3}");
}

#[test]
fn sloped_wall_courses_stay_level() {
    let Some(ctx) = gpu_context_or_skip("sloped_wall_courses_stay_level") else { return };

    // 4 x 2 room whose floor climbs smoothly from z=0 at x=0 to z=0.88 at x=4; camera looks north
    // at the continuous north wall.
    let mut b = WorldBuilder::new();
    let patch = b.euclidean_room(4, 2, 0.0, 2.4, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, false, 0);
    b.set_uv_origin(&patch, UvOrigin::ZERO).unwrap();
    let mut heights = Vec::with_capacity(5 * 3);
    for _gy in 0..=2usize {
        for gx in 0..=4usize {
            heights.push(gx as f32 * 0.22);
        }
    }
    b.set_floor_heights(&patch, &heights).unwrap();
    let world = b.finish(LevelMeta { fog_density: 0.0, ..LevelMeta::default() });

    let mut reg = AssetRegistry::builtin_starter();
    let mut o = MaterialOverride::new(striped_wall_img());
    o.world_uv = true;
    o.scale = 1.0;
    reg.set_material_override(mat::PLASTER, o).unwrap();

    // Stand in cell (1, 0) looking straight north (yaw = FRAC_PI_2, pitch = 0) across the sloped floor at the north wall.
    let cam = Camera {
        cell: patch.at(1, 0),
        pos: [0.85, 0.15, 1.35],
        yaw: std::f32::consts::FRAC_PI_2,
        pitch: 0.0,
        ..Camera::default()
    };
    let (rgba, _) = render_scene(
        &ctx,
        &world,
        &reg,
        cam,
        ShadingModel::Stylised,
        DebugView::Albedo,
        SkySettings::default(),
        EV100_UNITY,
    );
    save_shot("r19b_wall_courses.png", &rgba);

    // At height z = 1.35 (camera horizon) across cells x=0..3 on the north wall (y=2.0 in patch,
    // y=1.0 in north row), horizontal courses must sample the same stripe brightness at the same
    // screen row regardless of the rising floor underneath.
    let row_y = H / 2;
    let mut lumas = Vec::new();
    for x in (W / 4)..(3 * W / 4) {
        lumas.push(px_rgb(&rgba, x, row_y)[0]);
    }
    let mn = *lumas.iter().min().unwrap();
    let mx = *lumas.iter().max().unwrap();
    println!("R19b sloped wall horizon row {row_y}: min_r={mn}, max_r={mx}");
    assert!(mx - mn <= 6, "wall courses tilted with sloped floor along horizon row: min={mn}, max={mx}");
}

#[test]
#[ignore = "manual timing measurement for R19b budget report"]
fn bench_macro_light_pass() {
    let Some(ctx) = physical_context_or_skip("bench_macro_light_pass") else { return };

    let mut b = WorldBuilder::new();
    let patch = b.euclidean_room(16, 16, 0.0, 16.0, mat::CONCRETE, mat::CONCRETE, mat::CEIL_TILE, true, 0);
    b.set_uv_origin(&patch, UvOrigin::ZERO).unwrap();
    let world = b.finish(LevelMeta { fog_density: 0.0, ..LevelMeta::default() });
    let cam = Camera { cell: patch.at(8, 8), pos: [0.05, 0.05, 14.0], yaw: 0.0, pitch: -1.55, ..Camera::default() };

    for shading in [ShadingModel::Stylised, ShadingModel::Physical] {
        for (label, world_uv, macro_strength) in [("off", false, 0.0), ("world_macro", true, 1.0)] {
            let mut reg = AssetRegistry::builtin_starter();
            let mut o = MaterialOverride::new(solid_img(16, 16, [128, 128, 128, 255]));
            o.world_uv = world_uv;
            o.scale = 1.0;
            o.macro_strength = macro_strength;
            reg.set_material_override(mat::CONCRETE, o).unwrap();

            let cfg = RenderConfig {
                shading,
                quality: RayQuality::High,
                upscale_mode: UpscaleMode::Bilinear,
                quality_preset: QualityPreset::NativeAA,
                output_size: (1280, 720), // 0.9216 Mpx
                ..RenderConfig::default()
            };
            let mut r = renderer_for(&ctx, cfg);
            r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(&world, &LightBake::flat(world.len(), 0.0)));
            r.upload_material_overrides(&ctx.device, &ctx.queue, &reg);

            r.set_gpu_timing(true);
            // Warmup
            for _ in 0..8 {
                let _ = render_frames(&ctx, &mut r, 1, |_| FrameScene {
                    world: Some(&world),
                    camera: cam,
                    fog_density: 0.0,
                    ..FrameScene::default()
                });
            }
            let mut light_ms = Vec::new();
            let mut traced_ms = Vec::new();
            for _ in 0..30 {
                let _ = render_frames(&ctx, &mut r, 1, |_| FrameScene {
                    world: Some(&world),
                    camera: cam,
                    fog_density: 0.0,
                    ..FrameScene::default()
                });
                if let Some(t) = r.gpu_pass_ms() {
                    if let Some(&(_, lm)) = t.passes.iter().find(|&&(id, _)| id == manifold_render::PassId::Light) {
                        light_ms.push(lm);
                    }
                    traced_ms.push(t.traced_ms);
                }
            }
            light_ms.sort_by(f64::total_cmp);
            traced_ms.sort_by(f64::total_cmp);
            let lm = light_ms.get(light_ms.len() / 2).copied().unwrap_or(f64::NAN);
            let tm = traced_ms.get(traced_ms.len() / 2).copied().unwrap_or(f64::NAN);
            println!("R19b 16x16 1280x720 ({shading:?}, {label}): light_median={lm:.4} ms, traced_median={tm:.4} ms");
        }
    }
}
