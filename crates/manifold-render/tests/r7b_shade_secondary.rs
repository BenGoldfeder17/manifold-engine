//! GPU and shader tests for R7b: `shade_secondary` surface textures, unshadowed local-light
//! sampling at secondary hits, indoor sun patches without open-sky gate, direct-vs-reflection
//! shading parity, exit-panel override parity, single-counted emitters, and probe module validation.

use manifold_assets::{
    AssetRegistry, AtlasImage, CoordSpace, MESH_TEX_SIZE, MaterialOverride, MeshAsset, MeshNode, MeshPlacement,
    PartBuilder,
};
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::{WALL_T, mat};
use manifold_core::gpu::pack_cells;
use manifold_core::view::Camera;
use manifold_core::visuals::EdgeVisuals;
use manifold_core::world::{EdgeKind, GeometryMode, LevelMeta, Light, Plane, Pose, SkySettings};
use manifold_light::{BakeConfig, bake};
use manifold_render::device::GpuContext;
use manifold_render::test_support::{manual_exposure, physical_context_or_skip, read_resolved_linear, renderer_for};
use manifold_render::{
    DebugView, FrameScene, GBufferSample, QualityPreset, RayQuality, RenderConfig, Renderer, ShadingModel, UpscaleMode,
    probe_shader_source,
};
use std::f32::consts::PI;

const FLOOR_MAT: u8 = 200;
const WALL_MAT: u8 = 201;
const ROOM_B_FLOOR_MAT: u8 = 202;

fn srgb_oetf(lin: f32) -> f32 {
    let x = lin.clamp(0.0, 1.0);
    if x <= 0.003_130_8 { 12.92 * x } else { 1.055 * x.powf(1.0 / 2.4) - 0.055 }
}

fn srgb_eotf_ch(c: f32) -> f32 {
    let x = c.max(0.0);
    if x <= 0.04045 { x / 12.92 } else { ((x + 0.055) / 1.055).powf(2.4) }
}

fn srgb_eotf(c: [f32; 3]) -> [f32; 3] {
    [srgb_eotf_ch(c[0]), srgb_eotf_ch(c[1]), srgb_eotf_ch(c[2])]
}

fn srgb_byte(lin: f32) -> u8 {
    (srgb_oetf(lin) * 255.0).round() as u8
}

fn phys_luminance(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

fn flat_rgb_override(rgb: [u8; 3], rough_byte: u8) -> MaterialOverride {
    let alb = AtlasImage { width: 4, height: 4, rgba: [rgb[0], rgb[1], rgb[2], 255].repeat(16) };
    let orm = AtlasImage { width: 4, height: 4, rgba: [255, rough_byte, 0, 255].repeat(16) };
    let mut ov = MaterialOverride::new(alb);
    ov.orm = Some(orm);
    ov
}

fn flat_override(lin_alb: f32, rough: f32) -> MaterialOverride {
    let b = srgb_byte(lin_alb);
    let rb = (rough.clamp(0.0, 1.0) * 255.0).round() as u8;
    flat_rgb_override([b, b, b], rb)
}

fn upload_overrides(ctx: &GpuContext, r: &mut Renderer, pairs: &[(u8, MaterialOverride)]) {
    let mut reg = AssetRegistry::empty();
    for (id, ov) in pairs {
        reg.set_material_override(*id, ov.clone()).expect("override");
    }
    r.upload_material_overrides(&ctx.device, &ctx.queue, &reg);
}

/// CPU twin of `env_brdf_approx` in `light_phys_brdf.wgsl`.
fn env_brdf_approx(f0: [f32; 3], rough: f32, ndv: f32) -> [f32; 3] {
    let r = rough.clamp(0.045, 1.0);
    let nv = ndv.clamp(0.0, 1.0);
    let a = r * r;
    let a2 = a * a;
    let u = a / (a + nv);
    let u2 = u * u;
    let inv_e_minus_1 =
        -2.334_653 * a - 0.381_639_3 * a2 - 0.108_439_5 * a * a2 + 0.189_038_3 * a * nv + 2.944_453 * a2 * nv
            - 0.730_963_9 * a * nv * nv
            - 0.037_294_14 * u
            + 1.534_879 * u2
            - 1.882_206 * u * u2
            + 1.311_699 * u * a
            + 1.888_81 * u2 * a
            + 2.643_497 * u * nv;
    let e_ss = 1.0 / (1.0 + inv_e_minus_1.max(0.0));
    let om = 1.0 - nv;
    let f5 = om * om * om * om * om;
    let g_b = 40.023_04 * a + 4.245_918 * a2 - 21.751_72 * a * nv + 0.141_769_2 * u + 2.963_738 * u2
        - 11.481_37 * u * a
        - 28.477_89 * u * nv
        - 11.085_63 * r * u;
    let b = (f5 / (1.0 + g_b.max(0.0))).clamp(0.0, e_ss);
    let a_term = (e_ss - b).max(0.0);
    [f0[0] * a_term + b, f0[1] * a_term + b, f0[2] * a_term + b]
}

/// CPU twin of `spec_energy_comp` in `light_phys_brdf.wgsl`.
fn spec_energy_comp(f0: [f32; 3], rough: f32, ndv: f32) -> [f32; 3] {
    let e_ss = env_brdf_approx([1.0; 3], rough, ndv)[0].max(1.0e-3);
    let s = 1.0 / e_ss - 1.0;
    [1.0 + f0[0] * s, 1.0 + f0[1] * s, 1.0 + f0[2] * s]
}

/// Physical mirror throughput for `MAT_MIRROR` glass interior (`albedo = (0.94, 0.96, 0.98)`,
/// `rough = 0.01 -> 0.045`, `gloss = 0.97 > 0.92 -> metallic = 1.0`).
fn mirror_throughput(ndv: f32) -> [f32; 3] {
    let f0 = srgb_eotf([0.94, 0.96, 0.98]);
    let rough = 0.045;
    let brdf = env_brdf_approx(f0, rough, ndv);
    let comp = spec_energy_comp(f0, rough, ndv);
    [brdf[0] * comp[0], brdf[1] * comp[1], brdf[2] * comp[2]]
}

fn phys_cfg(quality: RayQuality) -> RenderConfig {
    RenderConfig {
        quality,
        upscale_mode: UpscaleMode::Bilinear,
        quality_preset: QualityPreset::NativeAA,
        output_size: (256, 144),
        debug_view: DebugView::None,
        shading: ShadingModel::Physical,
        ..RenderConfig::default()
    }
}

fn red_blue_split_tex_256() -> Vec<u8> {
    let side = MESH_TEX_SIZE as usize;
    let mut rgba = vec![0u8; side * side * 4];
    for y in 0..side {
        for x in 0..side {
            let o = (y * side + x) * 4;
            let c: [u8; 4] = if x < side / 2 { [200, 30, 30, 255] } else { [30, 30, 200, 255] };
            rgba[o..o + 4].copy_from_slice(&c);
        }
    }
    rgba
}

#[test]
fn mirror_shows_mesh_texture() {
    let Some(ctx) = physical_context_or_skip("mirror_shows_mesh_texture") else {
        return;
    };
    let mut b = WorldBuilder::new();
    let p = b.euclidean_room(5, 5, 0.0, 1.4, FLOOR_MAT, WALL_MAT, mat::SKY, true, 0);
    b.open_boundary(&p);
    // Mirror wall along x = 1 (west face of column 1, facing +x at x = 1 + WALL_T).
    for y in 1..=3 {
        b.set_kind(p.at(0, y), 0, EdgeKind::Wall);
        b.cell_mut(p.at(1, y)).wall_mat = mat::MIRROR;
    }

    // Sun shining from (-x, +z) high enough to clear the mirror wall top (z = 1.4) onto the box's -x face.
    let s_raw = [-0.45f32, 0.0, 0.893];
    let s_len = (s_raw[0] * s_raw[0] + s_raw[1] * s_raw[1] + s_raw[2] * s_raw[2]).sqrt();
    let sky = SkySettings {
        enabled: true,
        sun_dir: [s_raw[0] / s_len, s_raw[1] / s_len, s_raw[2] / s_len],
        sun_color: [1.0, 1.0, 1.0],
        sun_illuminance_lux: 100_000.0,
        ..SkySettings::default()
    };
    let world = b.finish(LevelMeta {
        name: "r7b_mirror_mesh_tex".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky,
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let mut baked = bake(&world, &BakeConfig::default());
    baked.ambient.fill([0.0; 4]);
    let gpu_cells = pack_cells(&world, &baked);

    // Textured box whose -x face has white vertex colour and UVs spanning [0, 1] horizontally:
    // left half (u < 0.5, y < 3.5) = red (200, 30, 30), right half (u >= 0.5, y > 3.5) = blue (30, 30, 200).
    let mut reg = AssetRegistry::empty();
    reg.set_material_override(FLOOR_MAT, flat_override(0.3, 1.0)).expect("floor ov");
    reg.set_material_override(WALL_MAT, flat_override(0.3, 1.0)).expect("wall ov");

    let mut pb = PartBuilder::new(0);
    pb.set_texture(0);
    let hx = 0.15f32;
    let hy = 0.45f32;
    let z0 = 0.10f32;
    let z1 = 1.05f32;
    let uvs = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];
    // -x face (facing mirror at x = 1.06): u = 0 at -hy (lower y, red), u = 1 at +hy (higher y, blue).
    pb.add_quad_uv(
        [[-hx, -hy, z0], [-hx, hy, z0], [-hx, hy, z1], [-hx, -hy, z1]],
        uvs,
        [-1.0, 0.0, 0.0],
        [1.0; 4],
        0.95,
        0.0,
    );
    // Remaining box faces for solid silhouette.
    pb.add_quad_uv(
        [[hx, hy, z0], [hx, -hy, z0], [hx, -hy, z1], [hx, hy, z1]],
        uvs,
        [1.0, 0.0, 0.0],
        [1.0; 4],
        0.95,
        0.0,
    );
    pb.add_quad_uv(
        [[-hx, -hy, z0], [hx, -hy, z0], [hx, -hy, z1], [-hx, -hy, z1]],
        uvs,
        [0.0, -1.0, 0.0],
        [1.0; 4],
        0.95,
        0.0,
    );
    pb.add_quad_uv(
        [[hx, hy, z0], [-hx, hy, z0], [-hx, hy, z1], [hx, hy, z1]],
        uvs,
        [0.0, 1.0, 0.0],
        [1.0; 4],
        0.95,
        0.0,
    );
    pb.add_quad_uv(
        [[-hx, -hy, z1], [-hx, hy, z1], [hx, hy, z1], [hx, -hy, z1]],
        uvs,
        [0.0, 0.0, 1.0],
        [1.0; 4],
        0.95,
        0.0,
    );
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    let asset = MeshAsset::finish_full(
        "r7b_split_box",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        Vec::new(),
        vec![red_blue_split_tex_256()],
        z1,
    );
    reg.add_mesh(asset, false).expect("add box");
    // Place box centred at world (2.35, 3.50) -> -x face at x = 2.20, y in [3.05, 3.95], z in [0.10, 1.05].
    let placements = [MeshPlacement {
        mesh_id: "r7b_split_box",
        pose: Pose::new(p.at(2, 3), 0.35, 0.50, 0.0),
        ..Default::default()
    }];
    let meshes = reg.build_gpu_frame(&world, &placements);

    let mut r = renderer_for(&ctx, phys_cfg(RayQuality::High));
    r.upload_cells(&ctx.device, &ctx.queue, &gpu_cells);
    r.upload_material_overrides(&ctx.device, &ctx.queue, &reg);
    r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);

    // Camera at world (1.90, 1.80, 0.60) looking toward mirror cell (1, 2) at (1.06, 2.50, 0.60).
    let cam_world = [1.90f32, 1.80, 0.60];
    let target = [1.0 + WALL_T, 2.50, 0.60];
    let yaw = (target[1] - cam_world[1]).atan2(target[0] - cam_world[0]);
    let cam = Camera { cell: p.at(1, 1), pos: [0.90, 0.80, 0.60], yaw, pitch: 0.0, ..Camera::default() };
    let post = manual_exposure(14.0);
    let (rw, rh) = r.render_size();
    let frames = 16usize;
    let mut rgb_sum = vec![[0.0f64; 3]; (rw * rh) as usize];
    for frame in 0..frames {
        let scene = FrameScene {
            world: Some(&world),
            camera: cam,
            meshes: Some(&meshes),
            sky,
            fog_density: 0.0,
            post,
            reset_history: frame == 0,
            ..FrameScene::default()
        };
        let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
        let res = read_resolved_linear(&ctx, &r);
        for (acc, px) in rgb_sum.iter_mut().zip(&res) {
            acc[0] += f64::from(px[0]);
            acc[1] += f64::from(px[1]);
            acc[2] += f64::from(px[2]);
        }
    }
    let g = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");

    let mirror_x = 1.0 + WALL_T;
    let face_x = 2.35 - hx;
    let mut red_sum = [0.0f64; 3];
    let mut red_cnt = 0usize;
    let mut blue_sum = [0.0f64; 3];
    let mut blue_cnt = 0usize;
    for (i, gs) in g.samples.iter().enumerate() {
        if gs.surf != GBufferSample::SURF_WALL || gs.index != 2 {
            continue;
        }
        let cx = (gs.cell - p.base) % p.w;
        let cy = (gs.cell - p.base) / p.w;
        if cx != 1 || cy != 2 {
            continue;
        }
        // Stay strictly inside the MAT_MIRROR glass interior (avoiding the frame border).
        if !(0.06..=0.94).contains(&gs.pos[1]) || !(0.10..=1.25).contains(&gs.pos[2]) {
            continue;
        }
        let hit_w = [cx as f32 + gs.pos[0], cy as f32 + gs.pos[1], gs.pos[2]];
        let d_in = [hit_w[0] - cam_world[0], hit_w[1] - cam_world[1], hit_w[2] - cam_world[2]];
        if d_in[0] >= -1.0e-4 {
            continue;
        }
        let refl = [-d_in[0], d_in[1], d_in[2]];
        let s = (face_x - mirror_x) / refl[0];
        let y_hit = hit_w[1] + refl[1] * s;
        let z_hit = hit_w[2] + refl[2] * s;
        if !(0.22..=0.92).contains(&z_hit) {
            continue;
        }
        let rgb = [
            rgb_sum[i][0] / frames as f64,
            rgb_sum[i][1] / frames as f64,
            rgb_sum[i][2] / frames as f64,
        ];
        if (3.12..=3.42).contains(&y_hit) {
            for ch in 0..3 {
                red_sum[ch] += rgb[ch];
            }
            red_cnt += 1;
        } else if (3.58..=3.88).contains(&y_hit) {
            for ch in 0..3 {
                blue_sum[ch] += rgb[ch];
            }
            blue_cnt += 1;
        }
    }
    assert!(red_cnt >= 20 && blue_cnt >= 20, "expected reflected box halves (red={red_cnt}, blue={blue_cnt})");
    let red_mean = [
        red_sum[0] / red_cnt as f64,
        red_sum[1] / red_cnt as f64,
        red_sum[2] / red_cnt as f64,
    ];
    let blue_mean = [
        blue_sum[0] / blue_cnt as f64,
        blue_sum[1] / blue_cnt as f64,
        blue_sum[2] / blue_cnt as f64,
    ];
    let red_ratio = red_mean[0] / red_mean[2].max(1.0e-9);
    let blue_ratio = blue_mean[2] / blue_mean[0].max(1.0e-9);
    eprintln!(
        "r7b test1 mirror_shows_mesh_texture: red_cnt={red_cnt} red_mean={red_mean:?} r/b={red_ratio:.3}; \
         blue_cnt={blue_cnt} blue_mean={blue_mean:?} b/r={blue_ratio:.3}"
    );
    assert!(red_ratio >= 3.0, "reflected red half r/b={red_ratio:.3} < 3.0 (red_mean={red_mean:?})");
    assert!(blue_ratio >= 3.0, "reflected blue half b/r={blue_ratio:.3} < 3.0 (blue_mean={blue_mean:?})");
}

#[test]
fn lit_panel_counted_once_at_ultra() {
    let Some(ctx) = physical_context_or_skip("lit_panel_counted_once_at_ultra") else {
        return;
    };
    let mut b = WorldBuilder::new();
    let p = b.euclidean_room(1, 1, 0.0, 2.0, FLOOR_MAT, WALL_MAT, mat::CEIL_TILE, false, 0);
    b.cell_mut(p.at(0, 0)).light = Light::On;

    let sky = SkySettings { enabled: false, ..SkySettings::default() };
    let world = b.finish(LevelMeta {
        name: "r7b_panel_once".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky,
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let mut baked = bake(&world, &BakeConfig::default());
    baked.ambient.fill([0.0; 4]);
    let gpu_cells = pack_cells(&world, &baked);

    let cam = Camera { cell: p.at(0, 0), pos: [0.22, 0.50, 1.05], yaw: 0.0, pitch: -0.95, ..Camera::default() };
    let post = manual_exposure(9.0);
    let overrides = [(FLOOR_MAT, flat_override(0.02, 1.0)), (WALL_MAT, flat_override(0.02, 1.0))];

    let measure = |quality: RayQuality| -> (f64, usize) {
        let mut r = renderer_for(&ctx, phys_cfg(quality));
        r.upload_cells(&ctx.device, &ctx.queue, &gpu_cells);
        upload_overrides(&ctx, &mut r, &overrides);
        let (rw, rh) = r.render_size();
        let frames = 32usize;
        let mut lum_sum = vec![0.0f64; (rw * rh) as usize];
        for frame in 0..frames {
            let scene = FrameScene {
                world: Some(&world),
                camera: cam,
                sky,
                fog_density: 0.0,
                post,
                reset_history: frame == 0,
                ..FrameScene::default()
            };
            let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
            let res = read_resolved_linear(&ctx, &r);
            for (acc, px) in lum_sum.iter_mut().zip(&res) {
                *acc += f64::from(phys_luminance([px[0], px[1], px[2]]));
            }
        }
        let g = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");
        let mut total = 0.0f64;
        let mut cnt = 0usize;
        for (i, gs) in g.samples.iter().enumerate() {
            if gs.surf == GBufferSample::SURF_FLOOR {
                total += lum_sum[i] / frames as f64;
                cnt += 1;
            }
        }
        (total / cnt.max(1) as f64, cnt)
    };

    let (high, h_cnt) = measure(RayQuality::High);
    let (ultra, u_cnt) = measure(RayQuality::Ultra);
    assert!(h_cnt >= 200 && u_cnt >= 200, "expected floor pixels (high={h_cnt}, ultra={u_cnt})");
    assert!(high > 1.0e-5, "expected lit floor at High, got {high}");
    let ratio = ultra / high;
    eprintln!("r7b test2 lit_panel_counted_once_at_ultra: high={high:.6} ultra={ultra:.6} ratio={ratio:.4}");
    assert!((0.97..=1.06).contains(&ratio), "Ultra / High = {ratio:.4} outside [0.97, 1.06]");
}

#[test]
fn gi_bounce_carries_local_light() {
    let Some(ctx) = physical_context_or_skip("gi_bounce_carries_local_light") else {
        return;
    };
    let mut b = WorldBuilder::new();
    // Room A = (0, 0) lit with bright floor and walls; Room B = (1, 0) unlit, joined by Open edge.
    let p = b.euclidean_room(2, 1, 0.0, 1.5, FLOOR_MAT, WALL_MAT, mat::CEIL_TILE, false, 0);
    b.cell_mut(p.at(0, 0)).light = Light::On;
    b.cell_mut(p.at(1, 0)).floor_mat = ROOM_B_FLOOR_MAT;

    let sky = SkySettings { enabled: false, ..SkySettings::default() };
    let world = b.finish(LevelMeta {
        name: "r7b_gi_bounce".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky,
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let mut baked = bake(&world, &BakeConfig::default());
    baked.ambient.fill([0.0; 4]);
    let gpu_cells = pack_cells(&world, &baked);

    let overrides = [
        (FLOOR_MAT, flat_override(0.8, 1.0)),
        (ROOM_B_FLOOR_MAT, flat_override(0.8, 1.0)),
        (WALL_MAT, flat_override(0.8, 1.0)),
    ];
    let cam_a = Camera { cell: p.at(0, 0), pos: [0.22, 0.50, 0.90], yaw: 0.0, pitch: -0.95, ..Camera::default() };
    let cam_b = Camera { cell: p.at(1, 0), pos: [0.80, 0.50, 0.90], yaw: PI, pitch: -0.95, ..Camera::default() };
    let post = manual_exposure(9.0);

    let measure_cell_floor = |quality: RayQuality, cam: Camera, target_cell: u32| -> (f64, usize) {
        let mut r = renderer_for(&ctx, phys_cfg(quality));
        r.set_probe_updates(false);
        r.upload_cells(&ctx.device, &ctx.queue, &gpu_cells);
        upload_overrides(&ctx, &mut r, &overrides);
        let (rw, rh) = r.render_size();
        let frames = 32usize;
        let mut lum_sum = vec![0.0f64; (rw * rh) as usize];
        for frame in 0..frames {
            let scene = FrameScene {
                world: Some(&world),
                camera: cam,
                sky,
                fog_density: 0.0,
                post,
                reset_history: frame == 0,
                ..FrameScene::default()
            };
            let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
            let res = read_resolved_linear(&ctx, &r);
            for (acc, px) in lum_sum.iter_mut().zip(&res) {
                *acc += f64::from(phys_luminance([px[0], px[1], px[2]]));
            }
        }
        let g = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");
        let mut total = 0.0f64;
        let mut cnt = 0usize;
        for (i, gs) in g.samples.iter().enumerate() {
            if gs.surf == GBufferSample::SURF_FLOOR && gs.cell == target_cell {
                total += lum_sum[i] / frames as f64;
                cnt += 1;
            }
        }
        (total / cnt.max(1) as f64, cnt)
    };

    let (a_high, a_cnt) = measure_cell_floor(RayQuality::High, cam_a, p.at(0, 0));
    let (b_high, bh_cnt) = measure_cell_floor(RayQuality::High, cam_b, p.at(1, 0));
    let (b_ultra, bu_cnt) = measure_cell_floor(RayQuality::Ultra, cam_b, p.at(1, 0));
    assert!(a_cnt >= 100 && bh_cnt >= 100 && bu_cnt >= 100, "floor counts a={a_cnt} bh={bh_cnt} bu={bu_cnt}");
    let gain = b_ultra - b_high;
    let frac = gain / a_high.max(1.0e-9);
    eprintln!(
        "r7b test3 gi_bounce_carries_local_light: a_high={a_high:.6} b_high={b_high:.6} \
         b_ultra={b_ultra:.6} gain={gain:.6} gain/a_high={frac:.4}"
    );
    assert!(
        gain >= 0.05 * a_high,
        "B floor GI bounce gain {gain:.6} ({frac:.4} of A) < 5% of A ({:.6})",
        0.05 * a_high
    );
}

#[test]
fn reflection_matches_direct_view() {
    let Some(ctx) = physical_context_or_skip("reflection_matches_direct_view") else {
        return;
    };
    let mut b = WorldBuilder::new();
    let p = b.euclidean_room(5, 5, 0.0, 1.5, FLOOR_MAT, WALL_MAT, mat::SKY, true, 0);
    b.open_boundary(&p);
    // Mirror wall on west edge of column 1 (facing +x at x = 1 + WALL_T).
    for y in 0..5 {
        b.set_kind(p.at(0, y), 0, EdgeKind::Wall);
        b.cell_mut(p.at(1, y)).wall_mat = mat::MIRROR;
    }
    // Diffuse wall on east edge of column 2 (facing -x at x = 3 - WALL_T), facing the sun and mirror.
    for y in 0..5 {
        b.set_kind(p.at(2, y), 0, EdgeKind::Wall);
    }

    // Sun at 45 deg shining from (-x, +z) onto the -x face at x = 2.94; clears mirror top z = 1.5 easily.
    // Sky gradient colours black and sun_intensity = 0 -> sky_sh = 0 while sun_illuminance_lux = 100_000.
    let inv_s2 = std::f32::consts::FRAC_1_SQRT_2;
    let sky = SkySettings {
        enabled: true,
        zenith_color: [0.0; 3],
        horizon_color: [0.0; 3],
        sun_intensity: 0.0,
        sun_dir: [-inv_s2, 0.0, inv_s2],
        sun_color: [1.0, 1.0, 1.0],
        sun_illuminance_lux: 100_000.0,
        ..SkySettings::default()
    };
    let world = b.finish(LevelMeta {
        name: "r7b_refl_parity".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky,
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let mut baked = bake(&world, &BakeConfig::default());
    baked.ambient.fill([0.0; 4]);
    let gpu_cells = pack_cells(&world, &baked);

    let overrides = [(FLOOR_MAT, flat_override(0.3, 1.0)), (WALL_MAT, flat_override(0.6, 1.0))];
    let post = manual_exposure(14.0);

    // Camera A looks directly at the east wall of cell (2, 2).
    let cam_direct = Camera { cell: p.at(2, 2), pos: [0.20, 0.50, 0.65], yaw: 0.0, pitch: 0.0, ..Camera::default() };
    // Camera B looks straight at the mirror on the west edge of cell (1, 2), reflecting the east wall of (2, 2).
    let cam_mirror = Camera { cell: p.at(1, 2), pos: [0.80, 0.50, 0.65], yaw: PI, pitch: 0.0, ..Camera::default() };

    let measure_center_wall = |cam: Camera, target_cell: u32, target_edge: u32| -> ([f64; 3], usize) {
        let mut r = renderer_for(&ctx, phys_cfg(RayQuality::High));
        r.set_probe_updates(false);
        r.upload_cells(&ctx.device, &ctx.queue, &gpu_cells);
        upload_overrides(&ctx, &mut r, &overrides);
        let (rw, rh) = r.render_size();
        let frames = 16usize;
        let mut rgb_sum = vec![[0.0f64; 3]; (rw * rh) as usize];
        for frame in 0..frames {
            let scene = FrameScene {
                world: Some(&world),
                camera: cam,
                sky,
                fog_density: 0.0,
                post,
                reset_history: frame == 0,
                ..FrameScene::default()
            };
            let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
            let res = read_resolved_linear(&ctx, &r);
            for (acc, px) in rgb_sum.iter_mut().zip(&res) {
                acc[0] += f64::from(px[0]);
                acc[1] += f64::from(px[1]);
                acc[2] += f64::from(px[2]);
            }
        }
        let g = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");
        let mut mean = [0.0f64; 3];
        let mut cnt = 0usize;
        // Central 40x24 patch around screen centre so mirror ndv ~= 1.0 and ray reflects squarely onto wall (2, 2).
        let x0 = rw / 2 - 20;
        let x1 = rw / 2 + 20;
        let y0 = rh / 2 - 12;
        let y1 = rh / 2 + 12;
        for y in y0..y1 {
            for x in x0..x1 {
                let i = (y * rw + x) as usize;
                let gs = g.samples[i];
                if gs.surf == GBufferSample::SURF_WALL && gs.cell == target_cell && gs.index == target_edge {
                    for ch in 0..3 {
                        mean[ch] += rgb_sum[i][ch] / frames as f64;
                    }
                    cnt += 1;
                }
            }
        }
        let inv = 1.0 / cnt.max(1) as f64;
        ([mean[0] * inv, mean[1] * inv, mean[2] * inv], cnt)
    };

    let (direct, d_cnt) = measure_center_wall(cam_direct, p.at(2, 2), 0);
    let (mirror, m_cnt) = measure_center_wall(cam_mirror, p.at(1, 2), 2);
    assert!(d_cnt >= 200 && m_cnt >= 200, "center wall counts direct={d_cnt} mirror={m_cnt}");

    let tp = mirror_throughput(1.0);
    let ratios = [mirror[0] / direct[0], mirror[1] / direct[1], mirror[2] / direct[2]];
    let rel_errs = [
        (ratios[0] - f64::from(tp[0])).abs() / f64::from(tp[0]),
        (ratios[1] - f64::from(tp[1])).abs() / f64::from(tp[1]),
        (ratios[2] - f64::from(tp[2])).abs() / f64::from(tp[2]),
    ];
    eprintln!(
        "r7b test4 reflection_matches_direct_view: direct={direct:?} mirror={mirror:?} \
         ratios={ratios:?} expected_tp={tp:?} rel_errs={rel_errs:?}"
    );
    for (ch, &err) in rel_errs.iter().enumerate() {
        assert!(
            err <= 0.10,
            "channel {ch} mirror/direct ratio {:.4} differs from expected throughput {:.4} by {:.2}% (> 10%)",
            ratios[ch],
            tp[ch],
            err * 100.0
        );
    }
}

#[test]
fn exit_panel_override_in_reflection() {
    let Some(ctx) = physical_context_or_skip("exit_panel_override_in_reflection") else {
        return;
    };
    let mut b = WorldBuilder::new();
    let p = b.euclidean_room(3, 3, 0.0, 1.6, FLOOR_MAT, WALL_MAT, mat::CEIL_TILE, false, 0);
    b.cell_mut(p.at(1, 1)).light = Light::On;
    // Mirror wall on west edge of (0, 1).
    b.cell_mut(p.at(0, 1)).wall_mat = mat::MIRROR;
    // Exit edge on east edge of (2, 1) with an edge wall-material carrying a red override.
    b.set_kind(p.at(2, 1), 0, EdgeKind::Exit);
    b.cell_mut(p.at(2, 1)).edges[0].visuals = EdgeVisuals { wall_mat: Some(mat::BRICK), frame_tint: None };

    let sky = SkySettings { enabled: false, ..SkySettings::default() };
    let world = b.finish(LevelMeta {
        name: "r7b_exit_panel_refl".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky,
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let mut baked = bake(&world, &BakeConfig::default());
    baked.ambient.fill([0.0; 4]);
    let gpu_cells = pack_cells(&world, &baked);

    let overrides = [
        (FLOOR_MAT, flat_override(0.3, 1.0)),
        (WALL_MAT, flat_override(0.4, 1.0)),
        (mat::BRICK, flat_rgb_override([230, 115, 115], 255)),
    ];
    let post = manual_exposure(9.0);

    // Camera A looks directly at the exit panel (east edge of (2, 1), y in [1.26, 1.74], z in [0.0, 1.05]).
    let cam_direct = Camera { cell: p.at(2, 1), pos: [0.15, 0.50, 0.52], yaw: 0.0, pitch: 0.0, ..Camera::default() };
    // Camera B looks straight at the mirror on west edge of (0, 1), seeing the exit panel reflected across the room.
    let cam_mirror = Camera { cell: p.at(0, 1), pos: [0.85, 0.50, 0.52], yaw: PI, pitch: 0.0, ..Camera::default() };

    let mut r = renderer_for(&ctx, phys_cfg(RayQuality::High));
    r.set_probe_updates(false);
    r.upload_cells(&ctx.device, &ctx.queue, &gpu_cells);
    upload_overrides(&ctx, &mut r, &overrides);
    let (rw, rh) = r.render_size();
    let frames = 16usize;

    // Direct exit-panel view.
    let mut direct_sum = vec![[0.0f64; 3]; (rw * rh) as usize];
    for frame in 0..frames {
        let scene = FrameScene {
            world: Some(&world),
            camera: cam_direct,
            sky,
            fog_density: 0.0,
            post,
            reset_history: frame == 0,
            ..FrameScene::default()
        };
        let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
        let res = read_resolved_linear(&ctx, &r);
        for (acc, px) in direct_sum.iter_mut().zip(&res) {
            acc[0] += f64::from(px[0]);
            acc[1] += f64::from(px[1]);
            acc[2] += f64::from(px[2]);
        }
    }
    let g_dir = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer direct");
    let mut dir_rgb = [0.0f64; 3];
    let mut dir_cnt = 0usize;
    const SURF_EXIT_PANEL: u32 = 8;
    for (i, gs) in g_dir.samples.iter().enumerate() {
        if gs.surf == SURF_EXIT_PANEL
            && gs.cell == p.at(2, 1)
            && (0.34..=0.66).contains(&gs.pos[1])
            && (0.20..=0.85).contains(&gs.pos[2])
        {
            for ch in 0..3 {
                dir_rgb[ch] += direct_sum[i][ch] / frames as f64;
            }
            dir_cnt += 1;
        }
    }
    assert!(dir_cnt >= 50, "expected direct exit panel pixels, got {dir_cnt}");
    for c in &mut dir_rgb {
        *c /= dir_cnt as f64;
    }

    // Reflected exit-panel view through mirror at x = WALL_T.
    let mut mir_sum = vec![[0.0f64; 3]; (rw * rh) as usize];
    for frame in 0..frames {
        let scene = FrameScene {
            world: Some(&world),
            camera: cam_mirror,
            sky,
            fog_density: 0.0,
            post,
            reset_history: frame == 0,
            ..FrameScene::default()
        };
        let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
        let res = read_resolved_linear(&ctx, &r);
        for (acc, px) in mir_sum.iter_mut().zip(&res) {
            acc[0] += f64::from(px[0]);
            acc[1] += f64::from(px[1]);
            acc[2] += f64::from(px[2]);
        }
    }
    let g_mir = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer mirror");
    let cam_world = [0.85f32, 1.50, 0.52];
    let mirror_x = WALL_T;
    let panel_x = 3.0 - WALL_T * 0.5;
    let mut ref_rgb = [0.0f64; 3];
    let mut ref_cnt = 0usize;
    for (i, gs) in g_mir.samples.iter().enumerate() {
        if gs.surf != GBufferSample::SURF_WALL || gs.cell != p.at(0, 1) || gs.index != 2 {
            continue;
        }
        if !(0.06..=0.94).contains(&gs.pos[1]) || !(0.10..=1.25).contains(&gs.pos[2]) {
            continue;
        }
        let hit_w = [gs.pos[0], 1.0 + gs.pos[1], gs.pos[2]];
        let d_in = [hit_w[0] - cam_world[0], hit_w[1] - cam_world[1], hit_w[2] - cam_world[2]];
        if d_in[0] >= -1.0e-4 {
            continue;
        }
        let refl = [-d_in[0], d_in[1], d_in[2]];
        let s = (panel_x - mirror_x) / refl[0];
        let y_hit = hit_w[1] + refl[1] * s;
        let z_hit = hit_w[2] + refl[2] * s;
        // Stay comfortably inside the Exit opening [1.26, 1.74] x [0.0, 1.05].
        if (1.34..=1.66).contains(&y_hit) && (0.20..=0.85).contains(&z_hit) {
            for ch in 0..3 {
                ref_rgb[ch] += mir_sum[i][ch] / frames as f64;
            }
            ref_cnt += 1;
        }
    }
    assert!(ref_cnt >= 30, "expected reflected exit panel pixels, got {ref_cnt}");
    for c in &mut ref_rgb {
        *c /= ref_cnt as f64;
    }

    // Account for mirror throughput and check per-channel agreement within 10%.
    let tp = mirror_throughput(1.0);
    let corrected = [
        ref_rgb[0] / f64::from(tp[0]),
        ref_rgb[1] / f64::from(tp[1]),
        ref_rgb[2] / f64::from(tp[2]),
    ];
    let ratios = [corrected[0] / dir_rgb[0], corrected[1] / dir_rgb[1], corrected[2] / dir_rgb[2]];
    eprintln!(
        "r7b test5 exit_panel_override_in_reflection: dir_cnt={dir_cnt} dir={dir_rgb:?} \
         ref_cnt={ref_cnt} ref={ref_rgb:?} corrected/dir={ratios:?}"
    );
    for (ch, &ratio) in ratios.iter().enumerate() {
        assert!(
            (0.90..=1.10).contains(&ratio),
            "exit panel channel {ch} reflected/direct ratio {ratio:.4} outside [0.90, 1.10] \
             (dir={dir_rgb:?}, ref={ref_rgb:?})"
        );
    }
}

#[test]
fn probe_module_validates() {
    let src = probe_shader_source();
    assert!(src.contains("fn shade_secondary("), "probe shader source missing shade_secondary");
    assert!(!src.contains("evaluate_material"), "probe shader source must not contain evaluate_material");
    let module = naga::front::wgsl::parse_str(&src).expect("probe WGSL parse");
    let mut validator =
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty());
    validator.validate(&module).expect("probe WGSL validate");
}

#[test]
fn indoor_sun_patch_in_reflection() {
    let Some(ctx) = physical_context_or_skip("indoor_sun_patch_in_reflection") else {
        return;
    };
    let mut b = WorldBuilder::new();
    // Closed 6x5 roofed room (ceil = 1.6), with a 2x1 open-sky roof slot at (3, 2) and (4, 2) (lid = 4.0).
    let p = b.euclidean_room(6, 5, 0.0, 1.6, FLOOR_MAT, WALL_MAT, mat::CEIL_TILE, false, 0);
    for x in [3u32, 4u32] {
        let c = b.cell_mut(p.at(x, 2));
        c.ceil = Plane::flat(4.0);
        c.ceil_mat = mat::SKY;
    }
    // Mirror wall along x = 1 (west face of column 1, facing +x at x = 1 + WALL_T).
    for y in 1..=3 {
        b.set_kind(p.at(0, y), 0, EdgeKind::Wall);
        b.cell_mut(p.at(1, y)).wall_mat = mat::MIRROR;
    }

    // Sun at 60 deg from +x: sun rays from roofed cell (2, 2) floor (x in [2.15, 2.75], y in [2.15, 2.85])
    // pass under the x=3 soffit (z < 1.6) into open-sky cells (3, 2) and (4, 2) and escape through z = 4.0.
    // Adjacent roofed cell (2, 3) floor is shadowed by roofed cells (3, 3) and (4, 3).
    let elev = 60.0f32.to_radians();
    let sky = SkySettings {
        enabled: true,
        sun_dir: [elev.cos(), 0.0, elev.sin()],
        sun_color: [1.0, 1.0, 1.0],
        sun_illuminance_lux: 100_000.0,
        ..SkySettings::default()
    };
    let world = b.finish(LevelMeta {
        name: "r7b_indoor_sun_patch".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky,
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let mut baked = bake(&world, &BakeConfig::default());
    baked.ambient.fill([0.0; 4]);
    let gpu_cells = pack_cells(&world, &baked);

    let overrides = [(FLOOR_MAT, flat_override(0.6, 1.0)), (WALL_MAT, flat_override(0.4, 1.0))];
    let mut r = renderer_for(&ctx, phys_cfg(RayQuality::High));
    r.upload_cells(&ctx.device, &ctx.queue, &gpu_cells);
    upload_overrides(&ctx, &mut r, &overrides);

    // Camera between mirror and row 2/3, looking at mirror (-x), pitched down to see both (2, 2) and (2, 3) floors.
    let cam_world = [2.45f32, 3.00, 1.05];
    let cam = Camera {
        cell: p.at(2, 3),
        pos: [0.45, 0.01, 1.05],
        yaw: PI,
        pitch: -20.0f32.to_radians(),
        ..Camera::default()
    };
    let post = manual_exposure(12.0);
    let (rw, rh) = r.render_size();
    let frames = 16usize;
    let mut lum_sum = vec![0.0f64; (rw * rh) as usize];
    for frame in 0..frames {
        let scene = FrameScene {
            world: Some(&world),
            camera: cam,
            sky,
            fog_density: 0.0,
            post,
            reset_history: frame == 0,
            ..FrameScene::default()
        };
        let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
        let res = read_resolved_linear(&ctx, &r);
        for (acc, px) in lum_sum.iter_mut().zip(&res) {
            *acc += f64::from(phys_luminance([px[0], px[1], px[2]]));
        }
    }
    let g = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");

    let mirror_x = 1.0 + WALL_T;
    let mut patch_sum = 0.0f64;
    let mut patch_cnt = 0usize;
    let mut shad_sum = 0.0f64;
    let mut shad_cnt = 0usize;
    for (i, gs) in g.samples.iter().enumerate() {
        if gs.surf != GBufferSample::SURF_WALL || gs.index != 2 {
            continue;
        }
        let cx = (gs.cell - p.base) % p.w;
        let cy = (gs.cell - p.base) / p.w;
        if cx != 1 || !(1..=3).contains(&cy) {
            continue;
        }
        if !(0.06..=0.94).contains(&gs.pos[1]) || !(0.10..=1.25).contains(&gs.pos[2]) {
            continue;
        }
        let hit_w = [cx as f32 + gs.pos[0], cy as f32 + gs.pos[1], gs.pos[2]];
        let d_in = [hit_w[0] - cam_world[0], hit_w[1] - cam_world[1], hit_w[2] - cam_world[2]];
        if d_in[2] >= -1.0e-4 || d_in[0] >= -1.0e-4 {
            continue;
        }
        let s = -hit_w[2] / d_in[2];
        let fx = mirror_x + (-d_in[0]) * s;
        let fy = hit_w[1] + d_in[1] * s;
        if !(2.18..=2.72).contains(&fx) {
            continue;
        }
        let lum = lum_sum[i] / frames as f64;
        if (2.18..=2.82).contains(&fy) {
            patch_sum += lum;
            patch_cnt += 1;
        } else if (3.18..=3.82).contains(&fy) {
            shad_sum += lum;
            shad_cnt += 1;
        }
    }
    assert!(
        patch_cnt >= 15 && shad_cnt >= 15,
        "expected reflected indoor floor samples (patch={patch_cnt}, shad={shad_cnt})"
    );
    let patch_mean = patch_sum / patch_cnt as f64;
    let shad_mean = shad_sum / shad_cnt as f64;
    let ratio = patch_mean / shad_mean.max(1.0e-9);
    eprintln!(
        "r7b test7 indoor_sun_patch_in_reflection: patch_cnt={patch_cnt} patch={patch_mean:.6} \
         shad_cnt={shad_cnt} shad={shad_mean:.6} ratio={ratio:.2}"
    );
    assert!(
        patch_mean >= 3.0 * shad_mean && patch_mean > 0.05,
        "reflected indoor sun patch ({patch_mean:.6}) must be >= 3x shadowed floor ({shad_mean:.6}) and lit (ratio={ratio:.2})"
    );
}
