//! R73: physical smooth floor shading across open, level-matching cell edges; sharp steps, walls,
//! and one-way links; CPU/GPU parity; and turned/mirrored portal seams.

use manifold_assets::{AssetRegistry, AtlasImage, MaterialOverride};
use manifold_core::WorldBuilder;
use manifold_core::builder::Patch;
use manifold_core::consts::mat;
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::topo::{pass_sight, unfold};
use manifold_core::view::Camera;
use manifold_core::world::{EdgeKind, LevelMeta, Plane, SkySettings, World};
use manifold_render::test_support::{
    manual_exposure, physical_context_or_skip, read_resolved_linear, render_frames, renderer_for,
};
use manifold_render::{
    DebugView, Denoise, DynamicLightInput, EV100_UNITY, FrameScene, GpuContext, PassId, QualityPreset, RayQuality,
    RenderConfig, ShadingModel, UpscaleMode,
};
use std::collections::HashMap;
use std::f32::consts::PI;
use std::path::PathBuf;

const W: u32 = 256;
const H: u32 = 144;

fn save_shot(name: &str, rgba: &[u8]) {
    let dir = std::env::var_os("MANIFOLD_R73_OUT")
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

fn uniform_grey_registry() -> AssetRegistry {
    let mut reg = AssetRegistry::builtin_starter();
    let mut o = MaterialOverride::new(solid_img(8, 8, [140, 140, 140, 255]));
    o.normal = Some(solid_img(8, 8, [128, 128, 255, 255]));
    o.orm = Some(solid_img(8, 8, [255, 255, 0, 0]));
    reg.set_material_override(mat::CONCRETE, o).unwrap();
    reg
}

fn sun_sky_elev20(east: bool) -> SkySettings {
    let el = 20.0_f32.to_radians();
    let (se, ce) = el.sin_cos();
    let sx = if east { ce } else { -ce };
    SkySettings {
        enabled: true,
        sun_dir: [sx, 0.0, se],
        sun_color: [1.0, 1.0, 1.0],
        sun_intensity: 2.0,
        zenith_color: [0.0, 0.0, 0.0],
        horizon_color: [0.0, 0.0, 0.0],
        ..SkySettings::default()
    }
}

fn luma_at(lin: &[[f32; 4]], x: u32, y: u32) -> f64 {
    let c = lin[(y * W + x) as usize];
    0.2126 * c[0] as f64 + 0.7152 * c[1] as f64 + 0.0722 * c[2] as f64
}

fn render_terrain_full(
    ctx: &GpuContext,
    world: &World,
    reg: &AssetRegistry,
    camera: Camera,
    shading: ShadingModel,
    sky: SkySettings,
    lights: &[DynamicLightInput],
) -> (Vec<u8>, Vec<[f32; 4]>, manifold_render::GBufferReadback, manifold_render::test_support::LightTargets) {
    let cfg = RenderConfig {
        shading,
        denoise: Denoise::Raw,
        quality: RayQuality::Low,
        upscale_mode: UpscaleMode::Bilinear,
        quality_preset: QualityPreset::NativeAA,
        output_size: (W, H),
        debug_view: DebugView::None,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(ctx, cfg);
    r.set_probe_updates(false);
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(world, &LightBake::flat(world.len(), 0.0)));
    r.upload_material_overrides(&ctx.device, &ctx.queue, reg);
    let post = manual_exposure(EV100_UNITY);
    let rgba = render_frames(ctx, &mut r, 4, |_| FrameScene {
        world: Some(world),
        camera,
        sky,
        dynamic_lights: lights,
        fog_density: 0.0,
        post,
        reset_history: true,
        ..FrameScene::default()
    });
    let lin = read_resolved_linear(ctx, &r);
    let gb = r.read_gbuffer(&ctx.device, &ctx.queue).unwrap();
    let lt = manifold_render::test_support::read_light_targets(ctx, &r);
    (rgba, lin, gb, lt)
}

fn render_terrain(
    ctx: &GpuContext,
    world: &World,
    reg: &AssetRegistry,
    camera: Camera,
    shading: ShadingModel,
    sky: SkySettings,
) -> (Vec<u8>, Vec<[f32; 4]>) {
    let (rgba, lin, _, _) = render_terrain_full(ctx, world, reg, camera, shading, sky, &[]);
    (rgba, lin)
}

fn terrain_8x8_world() -> (World, Patch) {
    let mut b = WorldBuilder::new();
    let patch = b.euclidean_room(8, 8, 0.0, 10.0, mat::CONCRETE, mat::CONCRETE, mat::SKY, true, 0);
    b.open_boundary(&patch);
    let mut heights = Vec::with_capacity(9 * 9);
    for j in 0..=8usize {
        for i in 0..=8usize {
            let h = 0.5 * (PI * i as f32 / 8.0).sin() * (PI * j as f32 / 8.0).sin();
            heights.push(h);
        }
    }
    b.set_floor_heights(&patch, &heights).unwrap();
    (b.finish(LevelMeta { fog_density: 0.0, ..LevelMeta::default() }), patch)
}

#[test]
fn rolling_ground_has_no_facet_steps() {
    let Some(ctx) = physical_context_or_skip("rolling_ground_has_no_facet_steps") else { return };
    let (world, patch) = terrain_8x8_world();
    let reg = uniform_grey_registry();
    let sky = sun_sky_elev20(true);

    // Camera at height 8 above the centre (4, 4) of the 8x8 room, north up (right = +x).
    let cam = Camera {
        cell: patch.at(4, 4),
        pos: [0.05, 0.05, 8.0],
        yaw: std::f32::consts::FRAC_PI_2,
        pitch: -1.55,
        ..Camera::default()
    };

    let (phys_rgba, phys_lin, phys_gb, _) =
        render_terrain_full(&ctx, &world, &reg, cam, ShadingModel::Physical, sky, &[]);
    let (styl_rgba, styl_lin) = render_terrain(&ctx, &world, &reg, cam, ShadingModel::Stylised, sky);
    save_shot("r73_terrain_physical.png", &phys_rgba);
    save_shot("r73_terrain_stylised.png", &styl_rgba);

    // Measure both +-1 px (2 px = 0.13 cells across the edge, confirming opposite cells in G-buffer)
    // and +-2 px (4 px = 0.27 cells, compared against the smooth interior 4-px gradient).
    let edge_ratios = |lin: &[[f32; 4]], off: u32| -> (f64, usize) {
        let mut max_r = 1.0f64;
        let mut count = 0usize;
        for y in 0..8u32 {
            for x in 1..8u32 {
                let c = world.cell(patch.at(x, y));
                let z = c.floor.at(0.0, 0.5);
                let p_cam = [x as f32 - 4.0, y as f32 + 0.5 - 4.0, z];
                if let Some((px, py)) = project(&cam, p_cam)
                    && px > off
                    && px + off + 1 < W
                {
                    assert_ne!(
                        phys_gb.at(px - off, py).cell,
                        phys_gb.at(px + off, py).cell,
                        "V({x},{y}) off={off} did not straddle edge"
                    );
                    let a = luma_at(lin, px - off, py);
                    let b = luma_at(lin, px + off, py);
                    assert!(a > 1e-4 && b > 1e-4, "dark pixel near vertical edge ({x},{y}): a={a}, b={b}");
                    max_r = max_r.max(a.max(b) / a.min(b));
                    count += 1;
                }
            }
        }
        for y in 1..8u32 {
            for x in 0..8u32 {
                let c = world.cell(patch.at(x, y));
                let z = c.floor.at(0.5, 0.0);
                let p_cam = [x as f32 + 0.5 - 4.0, y as f32 - 4.0, z];
                if let Some((px, py)) = project(&cam, p_cam)
                    && py > off
                    && py + off + 1 < H
                {
                    assert_ne!(
                        phys_gb.at(px, py - off).cell,
                        phys_gb.at(px, py + off).cell,
                        "H({x},{y}) off={off} did not straddle edge"
                    );
                    let a = luma_at(lin, px, py - off);
                    let b = luma_at(lin, px, py + off);
                    assert!(a > 1e-4 && b > 1e-4, "dark pixel near horizontal edge ({x},{y}): a={a}, b={b}");
                    max_r = max_r.max(a.max(b) / a.min(b));
                    count += 1;
                }
            }
        }
        (max_r, count)
    };

    let (phys_max_1, phys_cnt) = edge_ratios(&phys_lin, 1);
    let (phys_max_2, _) = edge_ratios(&phys_lin, 2);
    let (styl_max_1, _) = edge_ratios(&styl_lin, 1);
    let (styl_max_2, styl_cnt) = edge_ratios(&styl_lin, 2);

    // Physical interior smoothness: pixels 2 px and 4 px apart away from edges inside interior cells.
    let mut max_interior_2 = 1.0f64;
    let mut max_interior_4 = 1.0f64;
    for y in 1..7u32 {
        for x in 1..7u32 {
            let c = world.cell(patch.at(x, y));
            let p_cam = [x as f32 + 0.5 - 4.0, y as f32 + 0.5 - 4.0, c.floor.at(0.5, 0.5)];
            if let Some((px, py)) = project(&cam, p_cam)
                && px >= 3
                && px + 3 < W
                && py >= 3
                && py + 3 < H
            {
                for (off, dst) in [(1u32, &mut max_interior_2), (2u32, &mut max_interior_4)] {
                    let lh = luma_at(&phys_lin, px - off, py);
                    let rh = luma_at(&phys_lin, px + off, py);
                    let lv = luma_at(&phys_lin, px, py - off);
                    let rv = luma_at(&phys_lin, px, py + off);
                    *dst = dst.max(lh.max(rh) / lh.min(rh)).max(lv.max(rv) / lv.min(rv));
                }
            }
        }
    }

    println!(
        "R73 8x8 terrain ({phys_cnt} edges): phys +-1px={phys_max_1:.4} (interior 2px={max_interior_2:.4}), \
         phys +-2px={phys_max_2:.4} (interior 4px={max_interior_4:.4}), \
         styl +-1px={styl_max_1:.4}, styl +-2px={styl_max_2:.4} ({styl_cnt} edges)"
    );
    assert!(phys_cnt >= 40, "expected at least 40 interior edges in view, got {phys_cnt}");
    assert!(phys_max_1 < 1.06, "physical floor still shows facet step across +-1px: max ratio {phys_max_1:.4} >= 1.06");
    assert!(max_interior_2 < 1.06, "physical floor interior not smooth (2px): {max_interior_2:.4} >= 1.06");
    // At +-2 px (0.27 cells at H=144, z=8), the analytic smooth slope is ~1.066 plus ~2.5% sun jitter;
    // the edge ratio matches the smooth interior 4px slope within 4% (vs 1.33 faceted step in stylised).
    assert!(
        phys_max_2 / max_interior_4 < 1.04,
        "physical +-2px edge ratio ({phys_max_2:.4}) exceeds smooth interior 4px ({max_interior_4:.4}) by > 4%"
    );
    assert!(styl_max_2 > 1.15, "stylised control expected facet steps > 1.15, got {styl_max_2:.4}");
}

#[test]
fn steps_walls_and_one_way_links_are_not_smoothed() {
    let Some(ctx) = physical_context_or_skip("steps_walls_and_one_way_links_are_not_smoothed") else { return };
    let reg = uniform_grey_registry();
    // Sun from the WEST at 20 deg so east-side inner walls / steps cast no shadow on measured pixels.
    let sky = sun_sky_elev20(false);

    // 1 & 2. 3x1 open-sky room: west tilted (gx=0.2), middle flat +0.25 higher (step), east tilted
    //    (gx=-0.2) separated by a linked Wall edge.
    let mut b = WorldBuilder::new();
    let patch = b.euclidean_room(3, 1, 0.0, 10.0, mat::CONCRETE, mat::CONCRETE, mat::SKY, true, 0);
    b.open_boundary(&patch);
    let c_west = patch.at(0, 0);
    let c_mid = patch.at(1, 0);
    let c_east = patch.at(2, 0);
    b.cell_mut(c_west).floor = Plane::sloped(0.0, 0.2, 0.0);
    // West cell's east edge is at z = 0.10; middle cell is 0.25 cells higher (z = 0.35).
    b.cell_mut(c_mid).floor = Plane::flat(0.35);
    // East cell matches middle height at its west edge (z = 0.35), tilted the other way.
    b.cell_mut(c_east).floor = Plane::sloped(0.25, -0.2, 0.0);
    b.set_kind(c_mid, 0, EdgeKind::Wall);
    let world = b.finish(LevelMeta { fog_density: 0.0, ..LevelMeta::default() });

    let measure_two = |w: &World, cell: u32, cam_z: f32, p_center: [f32; 3], p_edge: [f32; 3]| -> (f64, f64) {
        let cam = Camera {
            cell,
            pos: [0.5, 0.5, cam_z],
            yaw: std::f32::consts::FRAC_PI_2,
            pitch: -1.55,
            ..Camera::default()
        };
        let (_, lin) = render_terrain(&ctx, w, &reg, cam, ShadingModel::Physical, sky);
        let (cx, cy) = project(&cam, p_center).expect("center in view");
        let (ex, ey) = project(&cam, p_edge).expect("edge sample in view");
        (luma_at(&lin, cx, cy), luma_at(&lin, ex, ey))
    };

    // Case 1 (step): west cell 0.05 cells from east edge vs centre.
    let (lw_c, lw_e) = measure_two(
        &world,
        c_west,
        1.2,
        [0.5, 0.5, world.cell(c_west).floor.at(0.5, 0.5)],
        [0.95, 0.5, world.cell(c_west).floor.at(0.95, 0.5)],
    );
    let diff_step = (lw_e - lw_c).abs() / lw_c.max(1e-9);
    println!("R73 step guard: center={lw_c:.5}, near_step={lw_e:.5}, rel_diff={:.4}", diff_step);
    assert!(lw_c > 1e-4, "west cell shadowed");
    assert!(diff_step < 0.02, "smoothed across a 0.25-cell step: rel_diff={diff_step:.4}");

    // Case 2 (wall): middle cell 0.05 cells inside the wall slab (wall face is at x = 1 - WALL_T = 0.94).
    let (lm_c, lm_e) = measure_two(&world, c_mid, 1.55, [0.5, 0.5, 0.35], [0.89, 0.5, 0.35]);
    let diff_wall = (lm_e - lm_c).abs() / lm_c.max(1e-9);
    println!("R73 wall guard: center={lm_c:.5}, near_wall={lm_e:.5}, rel_diff={:.4}", diff_wall);
    assert!(lm_c > 1e-4, "middle cell shadowed");
    assert!(diff_wall < 0.02, "smoothed across a wall link: rel_diff={diff_wall:.4}");

    // Case 3 (asymmetric one-way link): A (gx=0.2) -> B (flat, matching height 0.10) where B's west
    // edge already links back to C (flat, 0.10).
    let mut b3 = WorldBuilder::new();
    let mk = |wb: &mut WorldBuilder, floor: Plane| -> u32 {
        let id = wb.add_cell();
        let c = wb.cell_mut(id);
        c.floor = floor;
        c.ceil = Plane::flat(10.0);
        c.floor_mat = mat::CONCRETE;
        c.wall_mat = mat::CONCRETE;
        c.ceil_mat = mat::SKY;
        id
    };
    let a = mk(&mut b3, Plane::sloped(0.0, 0.2, 0.0));
    let b_cell = mk(&mut b3, Plane::flat(0.10));
    let c_cell = mk(&mut b3, Plane::flat(0.10));
    b3.link(b_cell, 2, c_cell, 0, EdgeKind::Open);
    b3.link_one_way(a, 0, b_cell, 2, EdgeKind::Open, false, 0.0);
    for id in [a, b_cell, c_cell] {
        b3.open_boundary(&Patch { base: id, w: 1, h: 1 });
    }
    let w3 = b3.finish(LevelMeta { fog_density: 0.0, ..LevelMeta::default() });
    assert!(
        manifold_core::solid::open_boundary_edge(w3.cell(a), 2),
        "cell A's west edge toward the sun must be an open boundary"
    );

    let (la_c, la_e) = measure_two(
        &w3,
        a,
        1.2,
        [0.5, 0.5, w3.cell(a).floor.at(0.5, 0.5)],
        [0.95, 0.5, w3.cell(a).floor.at(0.95, 0.5)],
    );
    let diff_one_way = (la_e - la_c).abs() / la_c.max(1e-9);
    println!("R73 one-way guard: center={la_c:.5}, near_link={la_e:.5}, rel_diff={:.4}", diff_one_way);
    assert!(la_c > 1e-4, "cell A shadowed");
    assert!(diff_one_way < 0.02, "smoothed across an asymmetric one-way link: rel_diff={diff_one_way:.4}");
}

#[test]
fn smoothing_keeps_hits_and_parity() {
    let Some(ctx) = physical_context_or_skip("smoothing_keeps_hits_and_parity") else { return };
    let (world, patch) = terrain_8x8_world();
    let cam = Camera {
        cell: patch.at(4, 4),
        pos: [0.05, 0.05, 8.0],
        yaw: std::f32::consts::FRAC_PI_2,
        pitch: -1.55,
        ..Camera::default()
    };

    for shading in [ShadingModel::Stylised, ShadingModel::Physical] {
        let cfg = RenderConfig {
            shading,
            quality: RayQuality::Low,
            upscale_mode: UpscaleMode::Bilinear,
            quality_preset: QualityPreset::NativeAA,
            output_size: (W, H),
            ..RenderConfig::default()
        };
        let mut r = renderer_for(&ctx, cfg);
        r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(&world, &LightBake::flat(world.len(), 0.0)));
        let rep = r.check_cpu_gpu_parity(&ctx.device, &ctx.queue, &world, cam);
        println!(
            "R73 parity ({shading:?}): {}/{} ({:.2}%)",
            rep.matching_pixels,
            rep.total_pixels,
            rep.agreement_ratio * 100.0
        );
        assert_eq!(rep.matching_pixels, rep.total_pixels, "{shading:?} parity mismatch on 8x8 terrain");
    }
}

#[test]
fn turned_and_mirrored_links_blend_correctly() {
    let Some(ctx) = physical_context_or_skip("turned_and_mirrored_links_blend_correctly") else { return };
    let reg = uniform_grey_registry();
    let dark_sky = SkySettings::default();

    // 1. Constant unfolded slope h(wx, wy) = 0.22*wx + 0.14*wy across a quarter-turn seam and a
    //    mirrored seam: pb's local (gx, gy) is rotated 90 deg or mirrored relative to pa, so a
    //    wrong normal transform would tilt shade_n near the seam and break both continuity and
    //    uniformity relative to pa's interior.
    // 2. Curved ridge across the same seams: smooth in physical (< 1.06) vs faceted in stylised (> 1.15).
    for (label, side_b, flip) in [("quarter_turn", 3u8, false), ("mirrored", 2u8, true)] {
        for (kind, curved) in [("constant_slope", false), ("curved_ridge", true)] {
            let mut b = WorldBuilder::new();
            let pa = b.euclidean_room(2, 2, 0.0, 10.0, mat::CONCRETE, mat::CONCRETE, mat::SKY, true, 0);
            let pb = b.euclidean_room(2, 2, 0.0, 10.0, mat::CONCRETE, mat::CONCRETE, mat::SKY, true, 0);
            b.seam(&pa, 0, 0, &pb, side_b, 0, 2, EdgeKind::Open, flip, 0.0);
            b.open_boundary(&pa);
            b.open_boundary(&pb);

            let snap = b.snapshot();
            let unfolded: HashMap<u32, _> =
                unfold(&snap, pa.at(0, 0), 6, 32, pass_sight).into_iter().map(|u| (u.cell, u.to_root)).collect();

            for p in [&pa, &pb] {
                let mut heights = Vec::with_capacity(9);
                for iy in 0..=2u32 {
                    for ix in 0..=2u32 {
                        let cx = ix.min(1);
                        let cy = iy.min(1);
                        let cell = p.at(cx, cy);
                        let xf = unfolded.get(&cell).expect("cell unfolded");
                        let [wx, wy] = xf.point([(ix - cx) as f32, (iy - cy) as f32]);
                        let h = if curved {
                            0.35 * (PI * wx / 4.0).sin() * (0.7 + 0.3 * (PI * (wy + 0.5) / 3.0).sin())
                        } else {
                            0.22 * wx + 0.14 * wy
                        };
                        heights.push(h);
                    }
                }
                b.set_floor_heights(p, &heights).unwrap();
            }
            let world = b.finish(LevelMeta { fog_density: 0.0, ..LevelMeta::default() });

            // Dynamic point light in pa(0, 0) unfolded across both rotated and mirrored portals.
            let lights = [DynamicLightInput {
                cell: pa.at(0, 0),
                pos: [0.05, 0.15, 1.55],
                radius: 8.0,
                color: [1.0, 1.0, 1.0],
                intensity: 16.0,
                spot_dir: [0.0; 3],
                spot_cos: 0.0,
                ..DynamicLightInput::default()
            }];

            // Close overhead camera above the portal seam x = 1.0 in pa(1, 0) so +-2 px spans ~0.04
            // cells (negligible 1/d^2 falloff while clearly straddling both cells across the seam).
            let seam_z = world.cell(pa.at(1, 0)).floor.at(1.0, 0.5);
            let cam = Camera {
                cell: pa.at(1, 0),
                pos: [0.95, 0.55, seam_z + 1.2],
                yaw: std::f32::consts::FRAC_PI_2,
                pitch: -1.55,
                ..Camera::default()
            };

            let (_, phys_lin, phys_gb, _) =
                render_terrain_full(&ctx, &world, &reg, cam, ShadingModel::Physical, dark_sky, &lights);
            let (_, styl_lin, _, _) =
                render_terrain_full(&ctx, &world, &reg, cam, ShadingModel::Stylised, dark_sky, &lights);

            let (px, py) = project(&cam, [1.0, 0.5, seam_z]).expect("seam midpoint in view");
            assert_ne!(
                phys_gb.at(px - 2, py).cell,
                phys_gb.at(px + 2, py).cell,
                "{label}/{kind}: sample pair did not straddle portal seam"
            );
            let pa_l = luma_at(&phys_lin, px - 2, py);
            let pb_l = luma_at(&phys_lin, px + 2, py);
            let sa_l = luma_at(&styl_lin, px - 2, py);
            let sb_l = luma_at(&styl_lin, px + 2, py);
            assert!(pa_l > 1e-4 && pb_l > 1e-4, "{label}/{kind}: dark pixel at seam: a={pa_l}, b={pb_l}");
            let phys_r = pa_l.max(pb_l) / pa_l.min(pb_l);
            let styl_r = sa_l.max(sb_l) / sa_l.min(sb_l);
            println!("R73 {label}/{kind}: physical edge ratio={phys_r:.4}, stylised={styl_r:.4}");
            assert!(phys_r < 1.06, "{label}/{kind}: seam edge jump too large in physical: {phys_r:.4}");
            if curved {
                assert!(styl_r > 1.15, "{label}/{kind}: stylised control expected facet jump > 1.15, got {styl_r:.4}");
            }
        }
    }
}

#[test]
#[ignore = "manual timing measurement for R73 budget report"]
fn bench_terrain_8x8() {
    let Some(ctx) = physical_context_or_skip("bench_terrain_8x8") else { return };
    let (world, patch) = terrain_8x8_world();
    let reg = uniform_grey_registry();
    let sky = sun_sky_elev20(true);
    let cam = Camera {
        cell: patch.at(4, 4),
        pos: [0.05, 0.05, 8.0],
        yaw: std::f32::consts::FRAC_PI_2,
        pitch: -1.55,
        ..Camera::default()
    };

    for shading in [ShadingModel::Stylised, ShadingModel::Physical] {
        let cfg = RenderConfig {
            shading,
            quality: RayQuality::High,
            upscale_mode: UpscaleMode::Bilinear,
            quality_preset: QualityPreset::NativeAA,
            output_size: (1280, 720),
            ..RenderConfig::default()
        };
        let mut r = renderer_for(&ctx, cfg);
        r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(&world, &LightBake::flat(world.len(), 0.0)));
        r.upload_material_overrides(&ctx.device, &ctx.queue, &reg);
        r.set_gpu_timing(true);
        for _ in 0..10 {
            let _ = render_frames(&ctx, &mut r, 1, |_| FrameScene {
                world: Some(&world),
                camera: cam,
                sky,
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
                sky,
                fog_density: 0.0,
                ..FrameScene::default()
            });
            if let Some(t) = r.gpu_pass_ms() {
                if let Some(&(_, lm)) = t.passes.iter().find(|&&(id, _)| id == PassId::Light) {
                    light_ms.push(lm);
                }
                traced_ms.push(t.traced_ms);
            }
        }
        light_ms.sort_by(f64::total_cmp);
        traced_ms.sort_by(f64::total_cmp);
        let lm = light_ms.get(light_ms.len() / 2).copied().unwrap_or(f64::NAN);
        let tm = traced_ms.get(traced_ms.len() / 2).copied().unwrap_or(f64::NAN);
        println!("R73 8x8 terrain 1280x720 ({shading:?}): light_median={lm:.4} ms, traced_median={tm:.4} ms");
    }
}
