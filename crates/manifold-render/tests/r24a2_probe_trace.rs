//! CPU and GPU tests for the physical probe ray-trace pass (R24a2).

use bytemuck::Zeroable;
use manifold_assets::{AssetRegistry, CoordSpace, MeshAsset, MeshNode, MeshPlacement, PartBuilder};
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::{EYE, WALL_T, mat};
use manifold_core::gpu::{GpuCell, LightBake, LightRef, pack_cells};
use manifold_core::topo::xf_of;
use manifold_core::view::Camera;
use manifold_core::world::{EdgeKind, LevelMeta, Light, NO_CELL, Plane, Pose, SkySettings};
use manifold_light::{BakeConfig, bake};
use manifold_render::fixtures::{FixtureId, fixture, render_fixture_with, upload_fixture};
use manifold_render::probes::{
    PROBE_DIST_UNKNOWN, PROBE_RAY_REACH, PROBE_RAYS, PROBE_TOP_CELLS, PROBES_PER_CELL, probe_position, probe_ray_dir,
};
use manifold_render::shading::{chart_code, dir_hit_to_root, dir_in_hit_chart, pack_pending_chart, pending_chart};
use manifold_render::test_support::{gpu_context_or_skip, manual_exposure, physical_context_or_skip, renderer_for};
use manifold_render::{
    DEFAULT_PHYSICAL_EV100, FrameScene, RayQuality, RenderConfig, Renderer, ShadingModel, UpscaleMode,
    probe_shader_source,
};
use std::collections::BTreeSet;

fn phys_config() -> RenderConfig {
    RenderConfig {
        quality: RayQuality::Low,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (64, 36),
        shading: ShadingModel::Physical,
        ..RenderConfig::default()
    }
}

fn setup_renderer(ctx: &manifold_render::GpuContext, cells: &[GpuCell], reg: &AssetRegistry) -> Renderer {
    let mut r = renderer_for(ctx, phys_config());
    r.upload_material_overrides(&ctx.device, &ctx.queue, reg);
    r.upload_cells(&ctx.device, &ctx.queue, cells);
    r
}

fn ray_inner_box_dist(o: [f32; 3], d: [f32; 3], lo: [f32; 3], hi: [f32; 3]) -> f32 {
    let mut best = f32::INFINITY;
    for axis in 0..3 {
        if d[axis] > 1.0e-7 {
            let t = (hi[axis] - o[axis]) / d[axis];
            if t >= 0.0 && t < best {
                best = t;
            }
        } else if d[axis] < -1.0e-7 {
            let t = (lo[axis] - o[axis]) / d[axis];
            if t >= 0.0 && t < best {
                best = t;
            }
        }
    }
    best
}

fn ray_outer_box_dist(o: [f32; 3], d: [f32; 3], lo: [f32; 3], hi: [f32; 3]) -> Option<f32> {
    let mut tmin = 0.0f32;
    let mut tmax = f32::INFINITY;
    for axis in 0..3 {
        if d[axis].abs() < 1.0e-8 {
            if o[axis] < lo[axis] || o[axis] > hi[axis] {
                return None;
            }
        } else {
            let inv = 1.0 / d[axis];
            let mut t0 = (lo[axis] - o[axis]) * inv;
            let mut t1 = (hi[axis] - o[axis]) * inv;
            if t0 > t1 {
                std::mem::swap(&mut t0, &mut t1);
            }
            tmin = tmin.max(t0);
            tmax = tmax.min(t1);
            if tmin > tmax {
                return None;
            }
        }
    }
    (tmin > 0.0).then_some(tmin)
}

fn dist_tol(d: f32) -> f32 {
    2.0e-3 * d + 1.0e-3
}

fn edge_n_cpu(e: u32) -> [f32; 2] {
    match e {
        0 => [1.0, 0.0],
        1 => [0.0, 1.0],
        2 => [-1.0, 0.0],
        _ => [0.0, -1.0],
    }
}

fn edge_t_cpu(e: u32) -> [f32; 2] {
    match e {
        0 => [0.0, 1.0],
        1 => [-1.0, 0.0],
        2 => [0.0, -1.0],
        _ => [1.0, 0.0],
    }
}

fn cross_dir_cpu(e: u32, e2: u32, flip: bool, v: [f32; 2]) -> [f32; 2] {
    let en = edge_n_cpu(e);
    let et = edge_t_cpu(e);
    let e2n = edge_n_cpu(e2);
    let e2t = edge_t_cpu(e2);
    let dn = v[0] * en[0] + v[1] * en[1];
    let dt = v[0] * et[0] + v[1] * et[1];
    let s = if flip { 1.0 } else { -1.0 };
    [-dn * e2n[0] + s * dt * e2t[0], -dn * e2n[1] + s * dt * e2t[1]]
}

fn dir_root_to_chart_cpu(v: [f32; 3], code: u32, walk_mirrored: bool, cam: bool) -> [f32; 3] {
    let v_cam = if cam { [-v[0], v[1], v[2]] } else { v };
    dir_in_hit_chart(v_cam, code, walk_mirrored != cam)
}

fn probe_emitter_sampled_cpu(probe_cell: &GpuCell, hit_surf: u32, hit_cell: u32) -> bool {
    const SURF_CEIL: u32 = 3;
    if hit_surf != SURF_CEIL {
        return true;
    }
    probe_cell.light_src.iter().any(|&raw| raw != NO_CELL && (raw & 0xFFFF) == hit_cell)
}

fn luma(rgb: [f32; 3]) -> f32 {
    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
}

fn single_root_node() -> Vec<MeshNode> {
    vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])]
}

#[test]
fn ray_distances_match_a_closed_room() {
    let Some(ctx) = physical_context_or_skip("ray_distances_match_a_closed_room") else { return };

    let mut wb = WorldBuilder::new();
    let c0 = wb.add_cell();
    wb.cell_mut(c0).floor = Plane::flat(0.0);
    wb.cell_mut(c0).ceil = Plane::flat(1.5);
    let world = wb.finish(LevelMeta::default());
    let packed = pack_cells(&world, &LightBake::flat(1, 0.5));
    let reg = AssetRegistry::empty();
    let mut r = setup_renderer(&ctx, &packed, &reg);

    let scene = FrameScene {
        world: Some(&world),
        camera: Camera { cell: 0, pos: [0.5, 0.5, EYE], ..Camera::default() },
        post: manual_exposure(DEFAULT_PHYSICAL_EV100),
        reset_history: true,
        ..FrameScene::default()
    };
    let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
    let rb = r.read_probe_rays(&ctx.device, &ctx.queue).expect("probe rays readback");
    let bi = rb.batch_index(0).expect("cell 0 in batch");

    let lo = [WALL_T, WALL_T, 0.0];
    let hi = [1.0 - WALL_T, 1.0 - WALL_T, 1.5];
    for p in 0..PROBES_PER_CELL {
        let pos = probe_position(&packed[0], p, PROBE_TOP_CELLS);
        for ray in 0..PROBE_RAYS {
            let dir = probe_ray_dir(0, p, ray, rb.frame);
            let want = ray_inner_box_dist(pos, dir, lo, hi);
            let got = rb.ray(bi, p, ray);
            assert!(got[3] > 0.0, "probe {p} ray {ray}: unexpected unknown/backface a={}", got[3]);
            assert!(
                (got[3] - want).abs() <= dist_tol(want),
                "probe {p} ray {ray}: got {} want {want} (tol {})",
                got[3],
                dist_tol(want)
            );
        }
    }
}

#[test]
fn rays_escape_to_the_sky_in_open_cells() {
    let Some(ctx) = physical_context_or_skip("rays_escape_to_the_sky_in_open_cells") else { return };

    let mut wb = WorldBuilder::new();
    let patch = wb.grid(5, 5);
    for c in patch.cells() {
        wb.cell_mut(c).floor = Plane::flat(0.0);
        wb.cell_mut(c).ceil = Plane::flat(10.0);
        wb.cell_mut(c).ceil_mat = mat::SKY;
    }
    wb.open_boundary(&patch);
    let world = wb.finish(LevelMeta::default());
    let packed = pack_cells(&world, &LightBake::flat(world.len(), 0.5));
    let reg = AssetRegistry::empty();
    let mut r = setup_renderer(&ctx, &packed, &reg);

    let centre = patch.at(2, 2);
    let sky = SkySettings { enabled: true, ..SkySettings::default() };
    let scene = FrameScene {
        world: Some(&world),
        camera: Camera { cell: centre, pos: [0.5, 0.5, EYE], ..Camera::default() },
        sky,
        post: manual_exposure(DEFAULT_PHYSICAL_EV100),
        reset_history: true,
        ..FrameScene::default()
    };
    let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
    let rb = r.read_probe_rays(&ctx.device, &ctx.queue).expect("probe rays readback");
    let bi = rb.batch_index(centre).expect("centre cell in batch");

    let mut sky_checked = 0usize;
    let mut floor_checked = 0usize;
    for p in 12..16u32 {
        for ray in 0..PROBE_RAYS {
            let d = probe_ray_dir(centre, p, ray, rb.frame);
            if d[2] > 0.2 {
                let got = rb.ray(bi, p, ray);
                assert!((got[3] - PROBE_RAY_REACH).abs() < 1.0e-2, "top probe {p} ray {ray}: a={}", got[3]);
                assert!(
                    got[0] > 0.0 && got[1] > 0.0 && got[2] > 0.0,
                    "top probe {p} ray {ray}: sky rgb not positive {:?}",
                    got
                );
                sky_checked += 1;
            }
        }
    }
    for p in 0..4u32 {
        for ray in 0..PROBE_RAYS {
            let d = probe_ray_dir(centre, p, ray, rb.frame);
            if d[2] < -0.2 {
                let want = 0.15 / (-d[2]);
                let got = rb.ray(bi, p, ray);
                assert!(
                    (got[3] - want).abs() <= dist_tol(want),
                    "floor probe {p} ray {ray}: got {} want {want}",
                    got[3]
                );
                floor_checked += 1;
            }
        }
    }
    assert!(sky_checked >= 8, "too few upward rays tested: {sky_checked}");
    assert!(floor_checked >= 8, "too few downward rays tested: {floor_checked}");
}

#[test]
fn sunlit_floor_is_brighter_than_shaded_floor() {
    let Some(ctx) = physical_context_or_skip("sunlit_floor_is_brighter_than_shaded_floor") else { return };

    let mut wb = WorldBuilder::new();
    let patch = wb.grid(8, 8);
    for c in patch.cells() {
        wb.cell_mut(c).floor = Plane::flat(0.0);
        wb.cell_mut(c).ceil = Plane::flat(10.0);
        wb.cell_mut(c).ceil_mat = mat::SKY;
        wb.cell_mut(c).floor_mat = mat::CONCRETE;
    }
    wb.open_boundary(&patch);
    for y in 0..8u32 {
        wb.set_kind(patch.at(3, y), 0, EdgeKind::Wall);
    }
    let world = wb.finish(LevelMeta::default());
    let packed = pack_cells(&world, &LightBake::flat(world.len(), 0.0));
    let reg = AssetRegistry::empty();
    let mut r = setup_renderer(&ctx, &packed, &reg);

    let sunlit_cell = patch.at(6, 4);
    let shaded_cell = patch.at(1, 4);
    let sky = SkySettings { enabled: true, sun_dir: [0.707_106_77, 0.0, 0.707_106_77], ..SkySettings::default() };

    let (mut sun_sum, mut sun_n) = ([0.0f64; 3], 0usize);
    let (mut shd_sum, mut shd_n) = ([0.0f64; 3], 0usize);
    for f in 0..4 {
        let scene = FrameScene {
            world: Some(&world),
            camera: Camera { cell: sunlit_cell, pos: [0.5, 0.5, EYE], ..Camera::default() },
            sky,
            post: manual_exposure(DEFAULT_PHYSICAL_EV100),
            reset_history: f == 0,
            ..FrameScene::default()
        };
        let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
        let rb = r.read_probe_rays(&ctx.device, &ctx.queue).expect("probe rays readback");
        for (cell, sum, count) in [(sunlit_cell, &mut sun_sum, &mut sun_n), (shaded_cell, &mut shd_sum, &mut shd_n)] {
            let bi = rb.batch_index(cell).expect("cell in batch");
            for p in 0..4u32 {
                for ray in 0..PROBE_RAYS {
                    let d = probe_ray_dir(cell, p, ray, rb.frame);
                    if d[2] < -0.3 {
                        let got = rb.ray(bi, p, ray);
                        for ch in 0..3 {
                            sum[ch] += f64::from(got[ch]);
                        }
                        *count += 1;
                    }
                }
            }
        }
    }
    assert!(sun_n >= 10 && shd_n >= 10, "too few floor rays: sunlit={sun_n}, shaded={shd_n}");
    let sun_mean = sun_sum.map(|v| (v / sun_n as f64) as f32);
    let shd_mean = shd_sum.map(|v| (v / shd_n as f64) as f32);
    for ch in 0..3 {
        assert!(sun_mean[ch] > 0.0, "sunlit ch {ch} not positive: {sun_mean:?}");
        assert!(sun_mean[ch] > shd_mean[ch] * 3.0, "ch {ch}: sunlit={sun_mean:?} not > 3x shaded={shd_mean:?}");
    }
}

#[test]
fn chart_packing_gives_the_probe_chart_direction() {
    let gluings: Vec<(u32, u32, bool)> = (0..4u32)
        .flat_map(|e| (0..4u32).flat_map(move |e2| [false, true].into_iter().map(move |flip| (e, e2, flip))))
        .collect();
    assert_eq!(gluings.len(), 32);

    let d0 = {
        let v = [0.37f32, -0.61, 0.70];
        let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        [v[0] / l, v[1] / l, v[2] / l]
    };
    let sun = {
        let v = [-0.52f32, 0.43, 0.74];
        let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        [v[0] / l, v[1] / l, v[2] / l]
    };

    let check_state = |d_hit: [f32; 3], r_mx: [f32; 2], r_my: [f32; 2], r_mirrored: bool| {
        let code = chart_code(r_mx, r_mirrored, false);
        let packed = pack_pending_chart(r_mirrored, code);
        assert_eq!(packed & !7, 0, "packed chart word has bits above 2: {packed:#x}");
        assert_eq!(pending_chart(packed), (u32::from(r_mirrored), code));

        let sun_chart = [r_mx[0] * sun[0] + r_my[0] * sun[1], r_mx[1] * sun[0] + r_my[1] * sun[1], sun[2]];
        for cam in [false, true] {
            let back = dir_hit_to_root(d_hit, code, r_mirrored != cam, cam);
            for k in 0..3 {
                assert!((back[k] - d0[k]).abs() < 1.0e-5, "dir_hit_to_root mismatch cam={cam}: {back:?} vs {d0:?}");
            }
            let got_sun = dir_root_to_chart_cpu(sun, code, r_mirrored, cam);
            for k in 0..3 {
                assert!(
                    (got_sun[k] - sun_chart[k]).abs() < 1.0e-5,
                    "dir_root_to_chart sun mismatch cam={cam}: {got_sun:?} vs {sun_chart:?}"
                );
            }
            let got_d = dir_root_to_chart_cpu(d0, code, r_mirrored, cam);
            for k in 0..3 {
                assert!(
                    (got_d[k] - d_hit[k]).abs() < 1.0e-5,
                    "dir_root_to_chart dir mismatch cam={cam}: {got_d:?} vs {d_hit:?}"
                );
            }
        }
    };

    let step = |d: [f32; 3], mx: [f32; 2], my: [f32; 2], m: bool, g: (u32, u32, bool)| {
        let nd = cross_dir_cpu(g.0, g.1, g.2, [d[0], d[1]]);
        let nmx = cross_dir_cpu(g.0, g.1, g.2, mx);
        let nmy = cross_dir_cpu(g.0, g.1, g.2, my);
        ([nd[0], nd[1], d[2]], nmx, nmy, m != g.2)
    };

    check_state(d0, [1.0, 0.0], [0.0, 1.0], false);
    for &g1 in &gluings {
        let (d1, mx1, my1, m1) = step(d0, [1.0, 0.0], [0.0, 1.0], false, g1);
        check_state(d1, mx1, my1, m1);
        for &g2 in &gluings {
            let (d2, mx2, my2, m2) = step(d1, mx1, my1, m1, g2);
            check_state(d2, mx2, my2, m2);
            for &g3 in &gluings {
                let (d3, mx3, my3, m3) = step(d2, mx2, my2, m2, g3);
                check_state(d3, mx3, my3, m3);
            }
        }
    }
}

#[test]
fn probe_emitter_rule() {
    let mut c = GpuCell::zeroed();
    c.light_src = [7, NO_CELL, NO_CELL, NO_CELL];
    const SURF_CEIL: u32 = 3;
    const SURF_WALL: u32 = 4;
    const SURF_MESH: u32 = 11;

    assert!(probe_emitter_sampled_cpu(&c, SURF_CEIL, 7));
    assert!(!probe_emitter_sampled_cpu(&c, SURF_CEIL, 8));
    assert!(probe_emitter_sampled_cpu(&c, SURF_MESH, 7));
    assert!(probe_emitter_sampled_cpu(&c, SURF_MESH, 8));
    assert!(probe_emitter_sampled_cpu(&c, SURF_WALL, 8));

    let src = probe_shader_source();
    let idx = src.find("fn fs_probe_trace").expect("fs_probe_trace in probe module");
    let body = &src[idx..];
    assert!(
        body.contains("shade_secondary(hit, lsamp, light_vis, probe_emitter_sampled("),
        "fs_probe_trace must pass probe_emitter_sampled(..) as shade_secondary's 4th argument"
    );
}

#[test]
fn listed_panels_are_left_out_of_probe_hits() {
    let Some(ctx) = physical_context_or_skip("listed_panels_are_left_out_of_probe_hits") else { return };

    let mut wb = WorldBuilder::new();
    let ra = wb.grid(2, 2);
    let rb = wb.grid(2, 2);
    for c in ra.cells().chain(rb.cells()) {
        wb.cell_mut(c).floor = Plane::flat(0.0);
        wb.cell_mut(c).ceil = Plane::flat(1.5);
        wb.cell_mut(c).ceil_mat = mat::CEIL_TILE;
    }
    wb.link(ra.at(1, 0), 0, rb.at(0, 0), 2, EdgeKind::Open);
    let panel_cell = ra.at(0, 0);
    wb.cell_mut(panel_cell).light = Light::On;
    let world = wb.finish(LevelMeta::default());

    let bake1 = bake(&world, &BakeConfig::default());
    let listed_b: Vec<(u32, u32)> = [(0u32, 0u32), (1, 0), (0, 1), (1, 1)]
        .into_iter()
        .filter(|&(bx, by)| bake1.lights[rb.at(bx, by) as usize].iter().any(|l| l.src == panel_cell))
        .collect();
    assert!(
        listed_b.contains(&(0, 0)),
        "expected room B(0,0) (with direct sight through the open link) to list A(0,0) panel in light_src"
    );
    let mut bake2 = bake1.clone();
    for c in rb.cells() {
        for slot in &mut bake2.lights[c as usize] {
            if slot.src == panel_cell {
                *slot = LightRef::NONE;
            }
        }
    }

    let packed1 = pack_cells(&world, &bake1);
    let packed2 = pack_cells(&world, &bake2);
    let reg = AssetRegistry::empty();

    let run = |packed: &[GpuCell]| -> (usize, f64) {
        let mut r = setup_renderer(&ctx, packed, &reg);
        let mut hits = 0usize;
        let mut lum_sum = 0.0f64;
        for f in 0..32u32 {
            let scene = FrameScene {
                world: Some(&world),
                camera: Camera { cell: rb.at(0, 0), pos: [0.5, 0.5, EYE], ..Camera::default() },
                sky: SkySettings { enabled: false, ..SkySettings::default() },
                post: manual_exposure(DEFAULT_PHYSICAL_EV100),
                reset_history: f == 0,
                ..FrameScene::default()
            };
            let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
            let rb_read = r.read_probe_rays(&ctx.device, &ctx.queue).expect("probe rays");
            for &(bx, by) in &listed_b {
                let c = rb.at(bx, by);
                let Some(bi) = rb_read.batch_index(c) else { continue };
                let ox = (bx + 2) as f32;
                let oy = by as f32;
                for p in 0..PROBES_PER_CELL {
                    let p0 = probe_position(&packed[c as usize], p, PROBE_TOP_CELLS);
                    for ray in 0..PROBE_RAYS {
                        let d = probe_ray_dir(c, p, ray, rb_read.frame);
                        let got = rb_read.ray(bi, p, ray);
                        if got[3] <= 0.0 {
                            continue;
                        }
                        let hx = ox + p0[0] + d[0] * got[3];
                        let hy = oy + p0[1] + d[1] * got[3];
                        let hz = p0[2] + d[2] * got[3];
                        if (hz - 1.5).abs() < 0.01 && (0.0..=1.0).contains(&hx) && (0.0..=1.0).contains(&hy) {
                            lum_sum += f64::from(luma([got[0], got[1], got[2]]));
                            hits += 1;
                        }
                    }
                }
            }
        }
        (hits, lum_sum / hits.max(1) as f64)
    };

    let (hits1, mean1) = run(&packed1);
    let (hits2, mean2) = run(&packed2);
    eprintln!(
        "listed_panels_are_left_out_of_probe_hits: hits1={hits1} mean1={mean1:.4} hits2={hits2} mean2={mean2:.4}"
    );
    assert!(hits1 >= 10 && hits2 >= 10, "too few ceiling-panel hits: w1={hits1}, w2={hits2}");
    assert_eq!(hits1, hits2, "expected identical hit rays in both worlds");
    assert!(mean2 > mean1 * 2.0, "unlisted panel mean {mean2:.4} not > 2x listed mean {mean1:.4}");
}

#[test]
fn back_faces_inside_a_closed_mesh() {
    let Some(ctx) = physical_context_or_skip("back_faces_inside_a_closed_mesh") else { return };

    let mut wb = WorldBuilder::new();
    let c0 = wb.add_cell();
    wb.cell_mut(c0).floor = Plane::flat(0.0);
    wb.cell_mut(c0).ceil = Plane::flat(1.5);
    let world = wb.finish(LevelMeta::default());
    let packed = pack_cells(&world, &LightBake::flat(1, 0.5));

    let mut reg = AssetRegistry::empty();
    let mut pb = PartBuilder::new(0);
    // Keep the box inside the room's wall slabs (WALL_T = 0.06 -> inner space [0.06, 0.94]^2)
    // while strictly enclosing all layers 0-2 probes at {0.25, 0.75}^2 x {0.15, 0.55, 0.95}.
    pb.add_box([-0.42, -0.42, 0.0], [0.42, 0.42, 0.95], [0.7, 0.7, 0.7, 1.0], 0.8, 0.0);
    let asset = MeshAsset::finish_full(
        "probe_test_box",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        single_root_node(),
        vec![pb.finish()],
        Vec::new(),
        Vec::new(),
        0.95,
    );
    reg.add_mesh(asset, false).expect("add box mesh");
    let placement = MeshPlacement {
        mesh_id: "probe_test_box",
        pose: Pose::new(0, 0.5, 0.5, 0.0),
        z_offset: 0.05,
        ..Default::default()
    };
    let mesh_frame = reg.build_gpu_frame(&world, &[placement]);

    let mut r = setup_renderer(&ctx, &packed, &reg);
    let scene = FrameScene {
        world: Some(&world),
        camera: Camera { cell: 0, pos: [0.5, 0.5, 1.3], ..Camera::default() },
        meshes: Some(&mesh_frame),
        post: manual_exposure(DEFAULT_PHYSICAL_EV100),
        reset_history: true,
        ..FrameScene::default()
    };
    let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
    let rb = r.read_probe_rays(&ctx.device, &ctx.queue).expect("probe rays");
    let bi = rb.batch_index(0).expect("cell 0 in batch");

    // Layers 0-2 (probes 0..12) lie strictly inside [0.05, 0.95]^2 x [0.05, 1.0].
    for p in 0..12u32 {
        let back_count = (0..PROBE_RAYS)
            .filter(|&ray| {
                let a = rb.ray(bi, p, ray)[3];
                a > -60_000.0 && a < 0.0
            })
            .count();
        assert!(back_count >= 7, "inside probe {p}: expected >= 7 back faces, got {back_count}");
    }

    // Layer 3 (probes 12..16, z = 1.35) lies above the box top (z = 1.0).
    let room_lo = [WALL_T, WALL_T, 0.0];
    let room_hi = [1.0 - WALL_T, 1.0 - WALL_T, 1.5];
    let box_lo = [0.08, 0.08, 0.05];
    let box_hi = [0.92, 0.92, 1.0];
    let mut top_hits = 0usize;
    for p in 12..16u32 {
        let p0 = probe_position(&packed[0], p, PROBE_TOP_CELLS);
        for ray in 0..PROBE_RAYS {
            let d = probe_ray_dir(0, p, ray, rb.frame);
            let got = rb.ray(bi, p, ray);
            assert!(got[3] >= 0.0, "above-box probe {p} ray {ray}: unexpected negative a={}", got[3]);
            if d[2] < -0.3 {
                let t_room = ray_inner_box_dist(p0, d, room_lo, room_hi);
                let t_box = ray_outer_box_dist(p0, d, box_lo, box_hi).unwrap_or(f32::INFINITY);
                let want = t_room.min(t_box);
                assert!(
                    (got[3] - want).abs() <= dist_tol(want),
                    "above-box probe {p} ray {ray}: got {} want {want}",
                    got[3]
                );
                if t_box < t_room {
                    top_hits += 1;
                }
            }
        }
    }
    assert!(top_hits >= 4, "expected >= 4 rays from layer 3 hitting box top, got {top_hits}");
}

#[test]
fn rays_beyond_reach_are_unknown_indoors() {
    let Some(ctx) = physical_context_or_skip("rays_beyond_reach_are_unknown_indoors") else { return };

    let mut wb = WorldBuilder::new();
    let patch = wb.grid(80, 80);
    for c in patch.cells() {
        wb.cell_mut(c).floor = Plane::flat(0.0);
        wb.cell_mut(c).ceil = Plane::flat(1.5);
    }
    let world = wb.finish(LevelMeta::default());
    let packed = pack_cells(&world, &LightBake::flat(world.len(), 0.5));
    let reg = AssetRegistry::empty();
    let mut r = setup_renderer(&ctx, &packed, &reg);

    let centre = patch.at(40, 40);
    let room_lo = [WALL_T, WALL_T, 0.0];
    let room_hi = [80.0 - WALL_T, 80.0 - WALL_T, 1.5];
    let mut unknown_seen = 0usize;
    let mut hit_seen = 0usize;

    for f in 0..64u32 {
        let scene = FrameScene {
            world: Some(&world),
            camera: Camera { cell: centre, pos: [0.5, 0.5, EYE], ..Camera::default() },
            sky: SkySettings { enabled: false, ..SkySettings::default() },
            post: manual_exposure(DEFAULT_PHYSICAL_EV100),
            reset_history: f == 0,
            ..FrameScene::default()
        };
        let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
        let rb = r.read_probe_rays(&ctx.device, &ctx.queue).expect("probe rays");
        let bi = rb.batch_index(centre).expect("centre cell in batch");

        for p in 0..PROBES_PER_CELL {
            let p0 = probe_position(&packed[centre as usize], p, PROBE_TOP_CELLS);
            let o_world = [40.0 + p0[0], 40.0 + p0[1], p0[2]];
            for ray in 0..PROBE_RAYS {
                let d = probe_ray_dir(centre, p, ray, rb.frame);
                let cpu_d = ray_inner_box_dist(o_world, d, room_lo, room_hi);
                let got = rb.ray(bi, p, ray)[3];
                if cpu_d > PROBE_RAY_REACH + 0.05 {
                    assert!(
                        (got - PROBE_DIST_UNKNOWN).abs() < 64.0,
                        "frame {f} probe {p} ray {ray}: cpu_d={cpu_d} > reach, expected unknown, got {got}"
                    );
                    unknown_seen += 1;
                } else if cpu_d < PROBE_RAY_REACH - 0.05 {
                    assert!(
                        (got - cpu_d).abs() <= dist_tol(cpu_d),
                        "frame {f} probe {p} ray {ray}: got {got} want {cpu_d}"
                    );
                    hit_seen += 1;
                }
            }
        }
    }
    assert!(unknown_seen >= 50, "expected >= 50 beyond-reach unknown rays, saw {unknown_seen}");
    assert!(hit_seen >= 1000, "expected >= 1000 in-reach hits, saw {hit_seen}");
}

#[test]
fn trace_is_deterministic() {
    let Some(ctx) = physical_context_or_skip("trace_is_deterministic") else { return };

    let mut wb = WorldBuilder::new();
    let patch = wb.grid(4, 4);
    for c in patch.cells() {
        wb.cell_mut(c).floor = Plane::flat(0.0);
        wb.cell_mut(c).ceil = Plane::flat(1.8);
    }
    let world = wb.finish(LevelMeta::default());
    let packed = pack_cells(&world, &LightBake::flat(world.len(), 0.5));
    let reg = AssetRegistry::empty();

    let run = || {
        let mut r = setup_renderer(&ctx, &packed, &reg);
        let mut out = Vec::new();
        for f in 0..3u32 {
            let scene = FrameScene {
                world: Some(&world),
                camera: Camera { cell: patch.at(1, 1), pos: [0.5, 0.5, EYE], ..Camera::default() },
                post: manual_exposure(DEFAULT_PHYSICAL_EV100),
                reset_history: f == 0,
                ..FrameScene::default()
            };
            let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
            out.push(r.read_probe_rays(&ctx.device, &ctx.queue).expect("probe rays"));
        }
        out
    };

    let a = run();
    let b = run();
    for (fa, fb) in a.iter().zip(&b) {
        assert_eq!(fa.frame, fb.frame);
        assert_eq!(fa.cells, fb.cells);
        assert_eq!(fa.texels.len(), fb.texels.len());
        for (i, (ta, tb)) in fa.texels.iter().zip(&fb.texels).enumerate() {
            assert_eq!(ta.map(f32::to_bits), tb.map(f32::to_bits), "frame {} texel {i} differs", fa.frame);
        }
    }
}

#[test]
fn portals_and_mirrors_keep_distances() {
    let Some(ctx) = physical_context_or_skip("portals_and_mirrors_keep_distances") else { return };

    let mut wb = WorldBuilder::new();
    let c0 = wb.add_cell();
    let c1 = wb.add_cell();
    for c in [c0, c1] {
        wb.cell_mut(c).floor = Plane::flat(0.0);
        wb.cell_mut(c).ceil = Plane::flat(1.5);
    }
    // Glue East (0) of cell 0 to North (1) of cell 1 with mirror flip = true.
    wb.link_ex(c0, 0, c1, 1, EdgeKind::Open, true, 0.0);
    let world = wb.finish(LevelMeta::default());
    let packed = pack_cells(&world, &LightBake::flat(2, 0.5));
    let reg = AssetRegistry::empty();
    let mut r = setup_renderer(&ctx, &packed, &reg);

    let scene = FrameScene {
        world: Some(&world),
        camera: Camera { cell: c0, pos: [0.5, 0.5, EYE], ..Camera::default() },
        post: manual_exposure(DEFAULT_PHYSICAL_EV100),
        reset_history: true,
        ..FrameScene::default()
    };
    let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
    let rb = r.read_probe_rays(&ctx.device, &ctx.queue).expect("probe rays");
    let bi = rb.batch_index(c0).expect("c0 in batch");

    // Verify the gluing transform maps cell 1 onto [1, 2] x [0, 1] in cell 0's chart.
    let xf_0_to_1 = xf_of(0, &world.cell(c0).edges[0]);
    let xf_1_to_0 = xf_0_to_1.inverse();
    let c1_center_in_0 = xf_1_to_0.point3([0.5, 0.5, 0.75]);
    assert!((c1_center_in_0[0] - 1.5).abs() < 1.0e-5 && (c1_center_in_0[1] - 0.5).abs() < 1.0e-5);

    // Unfolded room in cell 0's chart: cell 0 has walls on North, West, South (East open);
    // unfolded cell 1 sits at [1, 2] x [0, 1] with walls on East, North, South (West open).
    let room_lo = [WALL_T, WALL_T, 0.0];
    let room_hi = [2.0 - WALL_T, 1.0 - WALL_T, 1.5];

    let mut crossed_count = 0usize;
    for p in 0..PROBES_PER_CELL {
        let p0 = probe_position(&packed[c0 as usize], p, PROBE_TOP_CELLS);
        for ray in 0..PROBE_RAYS {
            let d = probe_ray_dir(c0, p, ray, rb.frame);
            let want = ray_inner_box_dist(p0, d, room_lo, room_hi);
            let got = rb.ray(bi, p, ray)[3];
            assert!(got > 0.0, "probe {p} ray {ray}: unexpected unknown/backface a={got}");
            assert!((got - want).abs() <= dist_tol(want), "probe {p} ray {ray}: got {got} want {want}");
            if p0[0] + d[0] * want > 1.0 {
                crossed_count += 1;
            }
        }
    }
    assert!(crossed_count >= 10, "expected >= 10 rays crossing the mirrored quarter-turn portal, got {crossed_count}");
}

#[test]
fn stylised_mode_has_no_probe_work() {
    let Some(ctx) = gpu_context_or_skip("stylised_mode_has_no_probe_work") else { return };
    let f = fixture(FixtureId::RoomLights);
    let cfg = RenderConfig {
        output_size: (128, 72),
        upscale_mode: UpscaleMode::Bilinear,
        shading: ShadingModel::Stylised,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(&ctx, cfg);
    upload_fixture(&ctx, &mut r, &f);
    let _ = render_fixture_with(&ctx, &mut r, &f, 2);

    assert!(r.read_probe_rays(&ctx.device, &ctx.queue).is_none());
    let mem = r.memory_report();
    assert!(mem.bytes_of("manifold-probe-rays").is_none());
    assert!(mem.bytes_of("manifold-probe-atlas").unwrap_or(0) <= 8);
}

#[test]
fn atlas_follows_the_level() {
    let Some(ctx) = physical_context_or_skip("atlas_follows_the_level") else { return };
    let reg = AssetRegistry::empty();
    let mut r = renderer_for(&ctx, phys_config());
    r.upload_material_overrides(&ctx.device, &ctx.queue, &reg);

    // 2-cell world -> 2 * 16 * 5 * 8 = 1,280 bytes.
    let mut wb2 = WorldBuilder::new();
    let p2 = wb2.grid(2, 1);
    let w2 = wb2.finish(LevelMeta::default());
    let c2 = pack_cells(&w2, &LightBake::flat(2, 0.5));
    r.upload_cells(&ctx.device, &ctx.queue, &c2);
    let s2 = FrameScene {
        world: Some(&w2),
        camera: Camera { cell: p2.at(0, 0), pos: [0.5, 0.5, EYE], ..Camera::default() },
        post: manual_exposure(DEFAULT_PHYSICAL_EV100),
        reset_history: true,
        ..FrameScene::default()
    };
    let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &s2);
    let st2 = r.probe_stats();
    assert_eq!(st2.capacity, 2);
    assert_eq!(st2.atlas_bytes, 1_280);

    // 1,100-cell world -> 983,040 bytes, 640 distinct cells all < 1,100.
    let mut wb1100 = WorldBuilder::new();
    let p1100 = wb1100.grid(55, 20);
    let w1100 = wb1100.finish(LevelMeta::default());
    assert_eq!(w1100.len(), 1100);
    let c1100 = pack_cells(&w1100, &LightBake::flat(1100, 0.5));
    r.upload_cells(&ctx.device, &ctx.queue, &c1100);
    let s1100 = FrameScene {
        world: Some(&w1100),
        camera: Camera { cell: p1100.at(27, 10), pos: [0.5, 0.5, EYE], ..Camera::default() },
        post: manual_exposure(DEFAULT_PHYSICAL_EV100),
        reset_history: true,
        ..FrameScene::default()
    };
    let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &s1100);
    let st1100 = r.probe_stats();
    assert_eq!(st1100.capacity, 1100);
    assert_eq!(st1100.atlas_bytes, 983_040);
    assert_eq!(st1100.last_batch.len(), 640);
    let uniq: BTreeSet<u32> = st1100.last_batch.iter().copied().collect();
    assert_eq!(uniq.len(), 640);
    assert!(st1100.last_batch.iter().all(|&c| c < 1100));
}
