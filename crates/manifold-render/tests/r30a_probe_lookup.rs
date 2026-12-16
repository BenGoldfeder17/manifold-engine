//! GPU tests for primary-hit probe irradiance lookup, edge blending across open/rotated/mirrored
//! doorways, mesh shading, fallback/update switching, finiteness, and determinism (R30a).

use manifold_assets::{AssetRegistry, CoordSpace, MeshAsset, MeshNode, MeshPlacement, PartBuilder};
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::gpu::{GpuCell, LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{EdgeKind, LevelMeta, Plane, Pose, SkySettings};
use manifold_render::fixtures::{ALL_FIXTURES, FixtureId, fixture, fnv1a64, render_fixture_with, upload_fixture};
use manifold_render::test_support::{manual_exposure, physical_context_or_skip, read_resolved_linear, renderer_for};
use manifold_render::{
    DebugView, EV100_UNITY, FrameScene, GBufferSample, RayQuality, RenderConfig, Renderer, ShadingModel, UpscaleMode,
};
use std::f32::consts::FRAC_PI_2;

fn lookup_config(size: (u32, u32)) -> RenderConfig {
    RenderConfig {
        quality: RayQuality::Low,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: size,
        debug_view: DebugView::DiffuseIrradiance,
        shading: ShadingModel::Physical,
        ..RenderConfig::default()
    }
}

fn setup_renderer(
    ctx: &manifold_render::GpuContext,
    cells: &[GpuCell],
    reg: &AssetRegistry,
    cfg: RenderConfig,
) -> Renderer {
    let mut r = renderer_for(ctx, cfg);
    r.upload_material_overrides(&ctx.device, &ctx.queue, reg);
    r.upload_cells(&ctx.device, &ctx.queue, cells);
    r
}

fn single_root_node() -> Vec<MeshNode> {
    vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])]
}

fn luma(px: [f32; 4]) -> f32 {
    0.2126 * px[0] + 0.7152 * px[1] + 0.0722 * px[2]
}

fn make_corridor_world() -> (manifold_core::world::World, [u32; 5]) {
    // Row C -- B -- A -- S (open edges East-West), S open-sky on the East end so sun (0.5, 0, 0.866)
    // shines unobstructed onto S's floor; closed room D joined to A via EdgeKind::Wall.
    let mut wb = WorldBuilder::new();
    let ps = wb.grid(1, 1);
    let s = ps.at(0, 0);
    let a = wb.add_cell();
    let b = wb.add_cell();
    let c = wb.add_cell();
    let d = wb.add_cell();

    for cell in [a, b, c, d] {
        wb.cell_mut(cell).floor = Plane::flat(0.0);
        wb.cell_mut(cell).ceil = Plane::flat(1.5);
        wb.cell_mut(cell).floor_mat = mat::CONCRETE;
        wb.cell_mut(cell).wall_mat = mat::CONCRETE;
        wb.cell_mut(cell).ceil_mat = mat::CONCRETE;
    }
    wb.cell_mut(s).floor = Plane::flat(0.0);
    wb.cell_mut(s).ceil = Plane::flat(10.0);
    wb.cell_mut(s).floor_mat = mat::CONCRETE;
    wb.cell_mut(s).wall_mat = mat::CONCRETE;
    wb.cell_mut(s).ceil_mat = mat::SKY;

    wb.link(c, 0, b, 2, EdgeKind::Open);
    wb.link(b, 0, a, 2, EdgeKind::Open);
    wb.link(a, 0, s, 2, EdgeKind::Open);
    wb.link(a, 1, d, 3, EdgeKind::Wall);
    wb.open_boundary(&ps);

    (wb.finish(LevelMeta::default()), [s, a, b, c, d])
}

fn corridor_sky() -> SkySettings {
    SkySettings { enabled: true, sun_dir: [0.5, 0.0, 0.866_025_4], ..SkySettings::default() }
}

/// Mean diffuse irradiance luminance in a 16x16 box centred on the target cell's floor image.
fn measure_cell_floor_e(
    ctx: &manifold_render::GpuContext,
    r: &mut Renderer,
    world: &manifold_core::world::World,
    cell: u32,
    sky: SkySettings,
    meshes: Option<&manifold_assets::MeshGpuFrame>,
) -> f32 {
    let scene = FrameScene {
        world: Some(world),
        camera: Camera { cell, pos: [0.5, 0.5, 1.3], yaw: 0.0, pitch: -1.5, ..Camera::default() },
        meshes,
        sky,
        post: manual_exposure(EV100_UNITY),
        reset_history: true,
        ..FrameScene::default()
    };
    let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
    let gbuf = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");
    let img = read_resolved_linear(ctx, r);

    let cx = gbuf.width / 2;
    let cy = gbuf.height / 2;
    let mut sum = 0.0f64;
    let mut count = 0usize;
    for y in cy.saturating_sub(8)..(cy + 8).min(gbuf.height) {
        for x in cx.saturating_sub(8)..(cx + 8).min(gbuf.width) {
            let s = gbuf.at(x, y);
            if s.cell == cell && s.surf == GBufferSample::SURF_FLOOR {
                let px = img[(y * gbuf.width + x) as usize];
                assert!(px.iter().all(|v| v.is_finite()), "non-finite pixel at ({x},{y}): {px:?}");
                sum += f64::from(luma(px));
                count += 1;
            }
        }
    }
    assert!(count >= 64, "cell {cell}: expected >= 64 floor pixels in 16x16 region, got {count}");
    (sum / count as f64) as f32
}

/// Measure 24 screen columns centred on the seam between `cell_a` and `cell_b`, returning
/// `(left_half_mean, right_half_mean, overall_mean, max_adj_diff, median_adj_diff)`.
fn measure_edge_seam(
    ctx: &manifold_render::GpuContext,
    r: &mut Renderer,
    world: &manifold_core::world::World,
    cam: Camera,
    sky: SkySettings,
    cell_a: u32,
    cell_b: u32,
) -> (f32, f32, f32, f32, f32) {
    let scene = FrameScene {
        world: Some(world),
        camera: cam,
        sky,
        post: manual_exposure(EV100_UNITY),
        reset_history: true,
        ..FrameScene::default()
    };
    let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
    let gbuf = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");
    let img = read_resolved_linear(ctx, r);

    let mid_y = gbuf.height / 2;
    let mut seam_x = None;
    for x in 14..gbuf.width.saturating_sub(14) {
        let c0 = gbuf.at(x, mid_y).cell;
        let c1 = gbuf.at(x + 1, mid_y).cell;
        if (c0 == cell_a && c1 == cell_b) || (c0 == cell_b && c1 == cell_a) {
            seam_x = Some(x);
            break;
        }
    }
    let sx = seam_x.unwrap_or_else(|| panic!("no transition between cell {cell_a} and {cell_b} on row {mid_y}"));
    let x0 = sx - 11;
    let mut cols = Vec::with_capacity(24);
    for x in x0..x0 + 24 {
        let mut sum = 0.0f64;
        let mut cnt = 0usize;
        for y in mid_y.saturating_sub(8)..(mid_y + 8).min(gbuf.height) {
            let s = gbuf.at(x, y);
            if s.surf == GBufferSample::SURF_FLOOR && (s.cell == cell_a || s.cell == cell_b) {
                sum += f64::from(luma(img[(y * gbuf.width + x) as usize]));
                cnt += 1;
            }
        }
        assert!(cnt >= 8, "column {x}: too few floor pixels ({cnt})");
        cols.push((sum / cnt as f64) as f32);
    }

    let left_mean = cols[10..12].iter().sum::<f32>() / 2.0;
    let right_mean = cols[12..14].iter().sum::<f32>() / 2.0;
    let mean = cols.iter().sum::<f32>() / cols.len() as f32;
    let mut diffs: Vec<f32> = cols.windows(2).map(|w| (w[1] - w[0]).abs()).collect();
    let max_diff = diffs.iter().copied().fold(0.0f32, f32::max);
    diffs.sort_by(|a, b| a.total_cmp(b));
    let median_diff = diffs[diffs.len() / 2];
    (left_mean, right_mean, mean, max_diff, median_diff)
}

#[test]
fn indirect_light_comes_through_the_opening() {
    let Some(ctx) = physical_context_or_skip("indirect_light_comes_through_the_opening") else { return };

    let (world, [_s, a, b, c, d]) = make_corridor_world();
    let packed = pack_cells(&world, &LightBake::flat(world.len(), 0.0));
    let reg = AssetRegistry::empty();
    let mut r = setup_renderer(&ctx, &packed, &reg, lookup_config((128, 72)));

    let sky = corridor_sky();
    let warm_scene = FrameScene {
        world: Some(&world),
        camera: Camera { cell: a, pos: [0.5, 0.5, 1.3], yaw: 0.0, pitch: -1.5, ..Camera::default() },
        sky,
        post: manual_exposure(EV100_UNITY),
        reset_history: true,
        ..FrameScene::default()
    };
    assert_eq!(r.warm_up_lighting(&ctx.device, &ctx.queue, &warm_scene, 40), 40);

    let e_a = measure_cell_floor_e(&ctx, &mut r, &world, a, sky, None);
    let e_b = measure_cell_floor_e(&ctx, &mut r, &world, b, sky, None);
    let e_c = measure_cell_floor_e(&ctx, &mut r, &world, c, sky, None);
    let e_d = measure_cell_floor_e(&ctx, &mut r, &world, d, sky, None);
    println!("R30a opening: E_A={e_a:.4}, E_B={e_b:.4}, E_C={e_c:.4}, E_D={e_d:.6}");

    assert!(e_b > 0.0, "E_B not positive: {e_b}");
    assert!(e_a > e_b, "expected E_A ({e_a}) > E_B ({e_b})");
    assert!(e_c < e_a, "expected E_C ({e_c}) < E_A ({e_a})");
    assert!(e_d < 0.02 * e_a, "closed room D leaked light: E_D={e_d} >= 0.02 * E_A ({})", 0.02 * e_a);
}

#[test]
fn no_seam_across_an_open_edge() {
    let Some(ctx) = physical_context_or_skip("no_seam_across_an_open_edge") else { return };

    let (world, [_s, a, b, _c, _d]) = make_corridor_world();
    let packed = pack_cells(&world, &LightBake::flat(world.len(), 0.0));
    let reg = AssetRegistry::empty();
    let mut r = setup_renderer(&ctx, &packed, &reg, lookup_config((160, 90)));

    let sky = corridor_sky();
    // yaw = PI/2 puts +x (East, across B|A) along screen +X columns.
    let cam = Camera { cell: a, pos: [0.02, 0.5, 1.3], yaw: FRAC_PI_2, pitch: -1.5, ..Camera::default() };
    let warm_scene = FrameScene {
        world: Some(&world),
        camera: cam,
        sky,
        post: manual_exposure(EV100_UNITY),
        reset_history: true,
        ..FrameScene::default()
    };
    assert_eq!(r.warm_up_lighting(&ctx.device, &ctx.queue, &warm_scene, 40), 40);

    let (_l, _r, mean, max_diff, median_diff) = measure_edge_seam(&ctx, &mut r, &world, cam, sky, b, a);
    let limit = 3.0 * median_diff + 0.02 * mean;
    println!("R30a open seam A|B: mean={mean:.4}, max_diff={max_diff:.4}, median={median_diff:.4}, limit={limit:.4}");
    assert!(mean > 0.0);
    assert!(max_diff <= limit, "seam jump {max_diff:.4} > limit {limit:.4}");
}

#[test]
fn no_seam_across_rotated_and_mirrored_doorways() {
    let Some(ctx) = physical_context_or_skip("no_seam_across_rotated_and_mirrored_doorways") else { return };

    let mut wb = WorldBuilder::new();
    let ps = wb.grid(1, 1);
    let s = ps.at(0, 0);
    let a = wb.add_cell();
    let b = wb.add_cell();
    let c = wb.add_cell();

    for cell in [a, b, c] {
        wb.cell_mut(cell).floor = Plane::flat(0.0);
        wb.cell_mut(cell).ceil = Plane::flat(1.5);
        wb.cell_mut(cell).floor_mat = mat::CONCRETE;
        wb.cell_mut(cell).wall_mat = mat::CONCRETE;
        wb.cell_mut(cell).ceil_mat = mat::CONCRETE;
    }
    wb.cell_mut(s).floor = Plane::flat(0.0);
    wb.cell_mut(s).ceil = Plane::flat(10.0);
    wb.cell_mut(s).floor_mat = mat::CONCRETE;
    wb.cell_mut(s).wall_mat = mat::CONCRETE;
    wb.cell_mut(s).ceil_mat = mat::SKY;

    // S on A's East edge (0); A's West edge (2) -> B's North edge (1) (quarter turn);
    // B's South edge (3) -> C's West edge (2) with flip = true (mirrored seam).
    wb.link(a, 0, s, 2, EdgeKind::Open);
    wb.link_ex(a, 2, b, 1, EdgeKind::Open, false, 0.0);
    wb.link_ex(b, 3, c, 2, EdgeKind::Open, true, 0.0);
    wb.open_boundary(&ps);

    let world = wb.finish(LevelMeta::default());
    let packed = pack_cells(&world, &LightBake::flat(world.len(), 0.0));
    let reg = AssetRegistry::empty();
    let mut r = setup_renderer(&ctx, &packed, &reg, lookup_config((160, 90)));

    let sky = corridor_sky();
    let warm_scene = FrameScene {
        world: Some(&world),
        camera: Camera { cell: a, pos: [0.5, 0.5, 1.3], yaw: FRAC_PI_2, pitch: -1.5, ..Camera::default() },
        sky,
        post: manual_exposure(EV100_UNITY),
        reset_history: true,
        ..FrameScene::default()
    };
    assert_eq!(r.warm_up_lighting(&ctx.device, &ctx.queue, &warm_scene, 40), 40);

    // Seam A|B: West edge (x=0) of A -> yaw = PI/2 puts x along screen X columns.
    let cam_ab = Camera { cell: a, pos: [0.02, 0.5, 1.3], yaw: FRAC_PI_2, pitch: -1.5, ..Camera::default() };
    let (l_ab, r_ab, mean_ab, max_ab, med_ab) = measure_edge_seam(&ctx, &mut r, &world, cam_ab, sky, a, b);
    let lim_ab = 3.0 * med_ab + 0.02 * mean_ab;
    let rel_ab = (l_ab - r_ab).abs() / l_ab.max(r_ab).max(1.0e-6);
    println!("R30a rotated seam A|B: L={l_ab:.4}, R={r_ab:.4}, rel={rel_ab:.3}, max={max_ab:.4}, lim={lim_ab:.4}");
    assert!(mean_ab > 0.0);
    assert!(max_ab <= lim_ab, "rotated seam A|B jump {max_ab:.4} > {lim_ab:.4}");
    assert!(rel_ab <= 0.25, "rotated seam A|B sides differ by {:.1}% > 25%", rel_ab * 100.0);

    // Seam B|C: South edge (y=0) of B -> yaw = 0 puts -y along screen +X columns.
    let cam_bc = Camera { cell: b, pos: [0.5, 0.02, 1.3], yaw: 0.0, pitch: -1.5, ..Camera::default() };
    let (l_bc, r_bc, mean_bc, max_bc, med_bc) = measure_edge_seam(&ctx, &mut r, &world, cam_bc, sky, b, c);
    let lim_bc = 3.0 * med_bc + 0.02 * mean_bc;
    let rel_bc = (l_bc - r_bc).abs() / l_bc.max(r_bc).max(1.0e-6);
    println!("R30a mirrored seam B|C: L={l_bc:.4}, R={r_bc:.4}, rel={rel_bc:.3}, max={max_bc:.4}, lim={lim_bc:.4}");
    assert!(mean_bc > 0.0);
    assert!(max_bc <= lim_bc, "mirrored seam B|C jump {max_bc:.4} > {lim_bc:.4}");
    assert!(rel_bc <= 0.25, "mirrored seam B|C sides differ by {:.1}% > 25%", rel_bc * 100.0);
}

#[test]
fn meshes_get_probe_light() {
    let Some(ctx) = physical_context_or_skip("meshes_get_probe_light") else { return };

    let (world, [_s, a, _b, _c, _d]) = make_corridor_world();
    let packed = pack_cells(&world, &LightBake::flat(world.len(), 0.0));

    let mut reg = AssetRegistry::empty();
    let mut pb = PartBuilder::new(0);
    pb.add_box([-0.15, -0.15, 0.0], [0.15, 0.15, 0.30], [0.7, 0.7, 0.7, 1.0], 0.8, 0.0);
    let asset = MeshAsset::finish_full(
        "r30a_box",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        single_root_node(),
        vec![pb.finish()],
        Vec::new(),
        Vec::new(),
        0.30,
    );
    reg.add_mesh(asset, false).expect("add box");
    let placement = MeshPlacement { mesh_id: "r30a_box", pose: Pose::new(a, 0.5, 0.5, 0.0), ..Default::default() };
    let mesh_frame = reg.build_gpu_frame(&world, &[placement]);

    let mut r = setup_renderer(&ctx, &packed, &reg, lookup_config((128, 72)));
    let sky = corridor_sky();
    let scene = FrameScene {
        world: Some(&world),
        camera: Camera { cell: a, pos: [0.5, 0.5, 1.3], yaw: 0.0, pitch: -1.5, ..Camera::default() },
        meshes: Some(&mesh_frame),
        sky,
        post: manual_exposure(EV100_UNITY),
        reset_history: true,
        ..FrameScene::default()
    };
    assert_eq!(r.warm_up_lighting(&ctx.device, &ctx.queue, &scene, 40), 40);
    let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
    let gbuf = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");
    let img = read_resolved_linear(&ctx, &r);

    let (mut mesh_sum, mut mesh_n) = (0.0f64, 0usize);
    let (mut floor_sum, mut floor_n) = (0.0f64, 0usize);
    for (s, px) in gbuf.samples.iter().zip(&img) {
        if s.cell != a {
            continue;
        }
        if s.surf == GBufferSample::SURF_MESH && s.normal[2] > 0.8 {
            mesh_sum += f64::from(luma(*px));
            mesh_n += 1;
        } else if s.surf == GBufferSample::SURF_FLOOR {
            floor_sum += f64::from(luma(*px));
            floor_n += 1;
        }
    }
    assert!(mesh_n >= 20 && floor_n >= 100, "too few pixels: mesh={mesh_n}, floor={floor_n}");
    let e_mesh = (mesh_sum / mesh_n as f64) as f32;
    let e_floor = (floor_sum / floor_n as f64) as f32;
    println!("R30a mesh probe light: E_mesh={e_mesh:.4}, E_floor={e_floor:.4}");
    assert!(e_mesh > 0.0, "box top received no probe light");
    assert!(e_mesh > e_floor / 3.0 && e_mesh < e_floor * 3.0, "E_mesh={e_mesh} not within 3x of E_floor={e_floor}");
}

#[test]
fn falls_back_until_probes_exist() {
    let Some(ctx) = physical_context_or_skip("falls_back_until_probes_exist") else { return };

    let mut wb = WorldBuilder::new();
    let patch = wb.grid(3, 3);
    for c in patch.cells() {
        wb.cell_mut(c).floor = Plane::flat(0.0);
        wb.cell_mut(c).ceil = Plane::flat(1.5);
        wb.cell_mut(c).floor_mat = mat::CONCRETE;
        wb.cell_mut(c).wall_mat = mat::CONCRETE;
        wb.cell_mut(c).ceil_mat = mat::CONCRETE;
    }
    // One open skylight cell in the corner supplies real indirect bounce light inside the room
    // (smaller than the unoccluded corner-ambient fill at the roofed centre).
    wb.cell_mut(patch.at(0, 0)).ceil = Plane::flat(6.0);
    wb.cell_mut(patch.at(0, 0)).ceil_mat = mat::SKY;
    let world = wb.finish(LevelMeta::default());
    let packed = pack_cells(&world, &LightBake::flat(world.len(), 0.5));
    let reg = AssetRegistry::empty();
    let mut r = setup_renderer(&ctx, &packed, &reg, lookup_config((128, 72)));

    let centre = patch.at(1, 1);
    let sky = SkySettings { enabled: true, ..SkySettings::default() };

    // Updates disabled before first frame: probes stay invalid and lookup falls back to fill.
    r.set_probe_updates(false);
    let _ = measure_cell_floor_e(&ctx, &mut r, &world, centre, sky, None);
    let e_fill = measure_cell_floor_e(&ctx, &mut r, &world, centre, sky, None);
    assert!(!r.probe_stats().valid);
    assert!(e_fill > 0.0, "expected positive fill irradiance, got {e_fill}");

    // Enable updates and warm up 40 frames: probes see bounced light from the corner skylight -> 0 < E < 0.9 * E_fill.
    r.set_probe_updates(true);
    let warm_scene = FrameScene {
        world: Some(&world),
        camera: Camera { cell: centre, pos: [0.5, 0.5, 1.3], yaw: 0.0, pitch: -1.5, ..Camera::default() },
        sky,
        post: manual_exposure(EV100_UNITY),
        reset_history: true,
        ..FrameScene::default()
    };
    assert_eq!(r.warm_up_lighting(&ctx.device, &ctx.queue, &warm_scene, 40), 40);
    assert!(r.probe_stats().valid);
    let e_warm = measure_cell_floor_e(&ctx, &mut r, &world, centre, sky, None);
    println!("R30a fallback: E_fill={e_fill:.4}, E_warm={e_warm:.4}");
    assert!(e_warm > 0.0, "warmed probe irradiance not positive");
    assert!(e_warm < 0.9 * e_fill, "expected E_warm ({e_warm}) < 0.9 * E_fill ({})", 0.9 * e_fill);

    // Freeze probes and render 4 more frames: frozen atlas stays read identically.
    r.set_probe_updates(false);
    let mut e_frozen = 0.0;
    for _ in 0..4 {
        e_frozen = measure_cell_floor_e(&ctx, &mut r, &world, centre, sky, None);
    }
    let rel = (e_frozen - e_warm).abs() / e_warm.max(1.0e-6);
    assert!(rel <= 1.0e-3, "frozen atlas drifted: E_frozen={e_frozen}, E_warm={e_warm}, rel={rel}");
}

#[test]
fn first_physical_frame_uses_probes() {
    let Some(ctx) = physical_context_or_skip("first_physical_frame_uses_probes") else { return };

    let mut wb = WorldBuilder::new();
    let patch = wb.grid(3, 3);
    for c in patch.cells() {
        wb.cell_mut(c).floor = Plane::flat(0.0);
        wb.cell_mut(c).ceil = Plane::flat(10.0);
        wb.cell_mut(c).floor_mat = mat::CONCRETE;
        wb.cell_mut(c).wall_mat = mat::CONCRETE;
        wb.cell_mut(c).ceil_mat = mat::SKY;
    }
    wb.open_boundary(&patch);
    let world = wb.finish(LevelMeta::default());
    let packed = pack_cells(&world, &LightBake::flat(world.len(), 0.5));
    let reg = AssetRegistry::empty();
    let mut r = setup_renderer(&ctx, &packed, &reg, lookup_config((128, 72)));

    let centre = patch.at(1, 1);
    let sky = SkySettings { enabled: true, ..SkySettings::default() };

    let e_frame1 = measure_cell_floor_e(&ctx, &mut r, &world, centre, sky, None);
    assert!(r.probe_stats().valid);
    for c in 0..9u32 {
        assert_eq!(r.probe_updates(c), 1, "cell {c} should have 1 update after frame 1");
    }

    let warm_scene = FrameScene {
        world: Some(&world),
        camera: Camera { cell: centre, pos: [0.5, 0.5, 1.3], yaw: 0.0, pitch: -1.5, ..Camera::default() },
        sky,
        post: manual_exposure(EV100_UNITY),
        reset_history: false,
        ..FrameScene::default()
    };
    assert_eq!(r.warm_up_lighting(&ctx.device, &ctx.queue, &warm_scene, 40), 40);
    let e_warm = measure_cell_floor_e(&ctx, &mut r, &world, centre, sky, None);

    let ratio = e_frame1 / e_warm.max(1.0e-6);
    println!("R30a first_physical_frame_uses_probes: E_frame1={e_frame1:.4}, E_warm={e_warm:.4}, ratio={ratio:.3}");
    assert!(
        (e_frame1 - e_warm).abs() / e_warm.max(1.0e-6) <= 0.35,
        "frame-1 E ({e_frame1}) not within 35% of warmed-up E ({e_warm}) (ratio {ratio:.3})"
    );
}

#[test]
fn lookup_is_finite() {
    let Some(ctx) = physical_context_or_skip("lookup_is_finite") else { return };

    for id in ALL_FIXTURES {
        let mut f = fixture(id);
        f.post = manual_exposure(EV100_UNITY);
        let cfg = RenderConfig {
            quality: RayQuality::High,
            upscale_mode: UpscaleMode::Bilinear,
            output_size: (128, 72),
            shading: ShadingModel::Physical,
            ..RenderConfig::default()
        };
        let mut r = renderer_for(&ctx, cfg);
        upload_fixture(&ctx, &mut r, &f);
        let _ = render_fixture_with(&ctx, &mut r, &f, 8);
        let resolved = read_resolved_linear(&ctx, &r);
        for (i, px) in resolved.iter().enumerate() {
            assert!(px.iter().all(|v| v.is_finite()), "fixture {id:?} pixel {i} non-finite: {px:?}");
        }
    }
}

#[test]
fn probe_lookup_is_deterministic() {
    let Some(ctx) = physical_context_or_skip("probe_lookup_is_deterministic") else { return };

    let mut f = fixture(FixtureId::RoomLights);
    f.post = manual_exposure(EV100_UNITY);
    let cfg = RenderConfig {
        quality: RayQuality::Low,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (128, 72),
        shading: ShadingModel::Physical,
        ..RenderConfig::default()
    };

    let run = || {
        let mut r = renderer_for(&ctx, cfg);
        upload_fixture(&ctx, &mut r, &f);
        let s = f.scene(true);
        let _ = r.warm_up_lighting(&ctx.device, &ctx.queue, &s, 8);
        let out = render_fixture_with(&ctx, &mut r, &f, 1);
        (fnv1a64(&out.rgba), fnv1a64(&out.resolved), out.resolved)
    };

    let (h1_rgba, h1_res, bytes1) = run();
    let (h2_rgba, h2_res, bytes2) = run();
    assert_eq!(h1_rgba, h2_rgba);
    assert_eq!(h1_res, h2_res);
    assert_eq!(bytes1, bytes2);
}
