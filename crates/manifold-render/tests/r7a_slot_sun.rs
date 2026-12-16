//! GPU tests for R7a: sun shadows at reflection and GI slot hits (jobs 7 and 9), portal chart
//! preservation at slot sun rays, secondary ranges (`env.ranges.y = 32`) and fogged miss escapes,
//! and exact single-counting of emitters sampled by the primary pixel.

use manifold_assets::{AssetRegistry, AtlasImage, MaterialOverride};
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::{WALL_T, mat};
use manifold_core::gpu::{LightRef, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{EdgeKind, GeometryMode, LevelMeta, Light, SkySettings};
use manifold_light::{BakeConfig, bake};
use manifold_render::device::GpuContext;
use manifold_render::test_support::{
    manual_exposure, physical_context_or_skip, read_light_targets, read_resolved_linear, render_frames, renderer_for,
};
use manifold_render::{
    DebugView, Denoise, FrameScene, GBufferSample, QualityPreset, RayQuality, RenderConfig, Renderer, ShadingModel,
    UpscaleMode,
};
use std::f32::consts::{FRAC_PI_2, PI};

const FLOOR_MAT: u8 = 200;
const WALL_MAT: u8 = 201;
const COURT_MAT: u8 = 202;

fn srgb_oetf(lin: f32) -> f32 {
    let x = lin.clamp(0.0, 1.0);
    if x <= 0.003_130_8 { 12.92 * x } else { 1.055 * x.powf(1.0 / 2.4) - 0.055 }
}

fn srgb_byte(lin: f32) -> u8 {
    (srgb_oetf(lin) * 255.0).round() as u8
}

fn phys_luminance(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

fn flat_override(albedo_byte: u8, rough_byte: u8) -> MaterialOverride {
    let alb = AtlasImage { width: 4, height: 4, rgba: [albedo_byte, albedo_byte, albedo_byte, 255].repeat(16) };
    let orm = AtlasImage { width: 4, height: 4, rgba: [255, rough_byte, 0, 255].repeat(16) };
    let mut ov = MaterialOverride::new(alb);
    ov.orm = Some(orm);
    ov
}

fn upload_overrides(ctx: &GpuContext, r: &mut Renderer, pairs: &[(u8, f32, f32)]) {
    let mut reg = AssetRegistry::empty();
    for &(id, lin_alb, rough) in pairs {
        let rb = (rough.clamp(0.0, 1.0) * 255.0).round() as u8;
        reg.set_material_override(id, flat_override(srgb_byte(lin_alb), rb)).expect("override");
    }
    r.upload_material_overrides(&ctx.device, &ctx.queue, &reg);
}

#[test]
fn mirror_shows_sun_shadow_on_reflected_floor() {
    let Some(ctx) = physical_context_or_skip("mirror_shows_sun_shadow_on_reflected_floor") else {
        return;
    };
    let mut b = WorldBuilder::new();
    let p = b.euclidean_room(6, 6, 0.0, 6.0, FLOOR_MAT, mat::PLASTER, mat::SKY, true, 0);
    b.open_boundary(&p);
    // Mirror wall along x = 1 (between columns 0 and 1, facing +x into column 1).
    for y in 0..6 {
        b.set_kind(p.at(0, y), 0, EdgeKind::Wall);
        b.cell_mut(p.at(1, y)).wall_mat = mat::MIRROR;
    }
    // One-cell wall stub at x = 3, y in [2, 3] casting a shadow band across (1, 2) and (2, 2).
    b.set_kind(p.at(2, 2), 0, EdgeKind::Wall);

    let elev = 40.0f32.to_radians();
    let sky = SkySettings {
        enabled: true,
        sun_dir: [elev.cos(), 0.0, elev.sin()],
        sun_color: [1.0, 1.0, 1.0],
        sun_illuminance_lux: 100_000.0,
        ..SkySettings::default()
    };
    let world = b.finish(LevelMeta {
        name: "r7a_mirror_shadow".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky,
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let mut baked = bake(&world, &BakeConfig::default());
    baked.ambient.fill([0.0; 4]);
    let gpu_cells = pack_cells(&world, &baked);

    let (w, h) = (256u32, 144u32);
    let cfg = RenderConfig {
        quality: RayQuality::High,
        upscale_mode: UpscaleMode::Bilinear,
        quality_preset: QualityPreset::NativeAA,
        output_size: (w, h),
        debug_view: DebugView::None,
        shading: ShadingModel::Physical,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(&ctx, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &gpu_cells);
    upload_overrides(&ctx, &mut r, &[(FLOOR_MAT, 0.5, 1.0)]);

    // Camera between mirror (x=1.06) and stub (x=3), looking straight at mirror (-x), pitched down.
    let cam =
        Camera { cell: p.at(2, 3), pos: [0.5, 0.01, 1.0], yaw: PI, pitch: -18.0f32.to_radians(), ..Camera::default() };
    let cam_world = [2.5f32, 3.01, 1.0];
    let mirror_x = 1.0 + WALL_T;
    let post = manual_exposure(14.0);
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

    let mut shad_sum = 0.0f64;
    let mut shad_cnt = 0usize;
    let mut lit_sum = 0.0f64;
    let mut lit_cnt = 0usize;
    for (i, gs) in g.samples.iter().enumerate() {
        if gs.surf != GBufferSample::SURF_WALL || gs.index != 2 {
            continue;
        }
        let cx = (gs.cell - p.base) % p.w;
        let cy = (gs.cell - p.base) / p.w;
        if cx != 1 {
            continue;
        }
        let hit_w = [cx as f32 + gs.pos[0], cy as f32 + gs.pos[1], gs.pos[2]];
        let d_in = [hit_w[0] - cam_world[0], hit_w[1] - cam_world[1], hit_w[2] - cam_world[2]];
        if d_in[2] >= -1.0e-4 {
            continue;
        }
        // Mirror normal is +x -> reflected ray reverses dx and keeps dy, dz.
        let s = -hit_w[2] / d_in[2];
        let fx = mirror_x + (-d_in[0]) * s;
        let fy = hit_w[1] + d_in[1] * s;
        if !(1.25..=2.75).contains(&fx) {
            continue;
        }
        let lum = lum_sum[i] / frames as f64;
        if (2.15..=2.85).contains(&fy) {
            shad_sum += lum;
            shad_cnt += 1;
        } else if (3.15..=3.85).contains(&fy) {
            lit_sum += lum;
            lit_cnt += 1;
        }
    }
    assert!(shad_cnt >= 20 && lit_cnt >= 20, "insufficient reflected floor px: shad={shad_cnt}, lit={lit_cnt}");
    let l_shad = shad_sum / shad_cnt as f64;
    let l_lit = lit_sum / lit_cnt as f64;
    let ratio = l_shad / l_lit.max(1.0e-12);
    eprintln!(
        "R7a test 1 (mirror_shadow): reflected_shad={l_shad:.5} ({shad_cnt} px), reflected_lit={l_lit:.5} ({lit_cnt} px), ratio={ratio:.4}"
    );
    assert!(l_lit > 1.0e-4, "reflected sunlit floor should be bright, got {l_lit}");
    assert!(ratio <= 0.30, "reflected shadow band too bright: ratio={ratio:.4} > 0.30");
}

#[test]
fn ultra_gi_bounce_respects_sun_shadow() {
    let Some(ctx) = physical_context_or_skip("ultra_gi_bounce_respects_sun_shadow") else {
        return;
    };
    let elev = 45.0f32.to_radians();
    let sky = SkySettings {
        enabled: true,
        sun_dir: [elev.cos(), 0.0, elev.sin()],
        sun_color: [1.0, 1.0, 1.0],
        sun_illuminance_lux: 100_000.0,
        ..SkySettings::default()
    };

    let measure_interior = |add_stub: bool| -> f64 {
        let mut b = WorldBuilder::new();
        // Interior 3x3 roofed (ceil 1.5, unlit) linked east to 4x3 open-sky courtyard (ceil 4.0).
        let room = b.euclidean_room(3, 3, 0.0, 1.5, FLOOR_MAT, WALL_MAT, mat::CEIL_TILE, false, 0);
        let court = b.euclidean_room(4, 3, 0.0, 4.0, COURT_MAT, WALL_MAT, mat::SKY, true, 0);
        b.open_boundary(&court);
        for y in 0..3 {
            b.link(room.at(2, y), 0, court.at(0, y), 2, EdgeKind::Open);
        }
        if add_stub {
            // Wall stub at courtyard x = 2 shadows courtyard columns 0 and 1 (in front of opening).
            for y in 0..3 {
                b.set_kind(court.at(1, y), 0, EdgeKind::Wall);
            }
        }
        let world = b.finish(LevelMeta {
            name: format!("r7a_gi_sun_stub_{add_stub}"),
            geometry_mode: GeometryMode::Euclidean,
            sky,
            fog_density: 0.0,
            ..LevelMeta::default()
        });
        let mut baked = bake(&world, &BakeConfig::default());
        baked.ambient.fill([0.0; 4]);
        let gpu_cells = pack_cells(&world, &baked);

        let (w, h) = (256u32, 144u32);
        let cfg = RenderConfig {
            quality: RayQuality::Ultra,
            upscale_mode: UpscaleMode::Bilinear,
            quality_preset: QualityPreset::NativeAA,
            output_size: (w, h),
            debug_view: DebugView::None,
            shading: ShadingModel::Physical,
            ..RenderConfig::default()
        };
        let mut r = renderer_for(&ctx, cfg);
        r.upload_cells(&ctx.device, &ctx.queue, &gpu_cells);
        upload_overrides(&ctx, &mut r, &[(FLOOR_MAT, 0.5, 1.0), (WALL_MAT, 0.4, 1.0), (COURT_MAT, 0.8, 1.0)]);

        // Camera in interior cell (2, 1) looking up at the unlit interior ceiling (normal -z),
        // whose downward GI hemisphere sees the sunlit courtyard floor directly through the open
        // east seam (direct sun cannot hit a downward-facing ceiling).
        let cam = Camera { cell: room.at(2, 1), pos: [0.3, 0.5, 0.4], yaw: 0.0, pitch: 1.25, ..Camera::default() };
        let post = manual_exposure(12.0);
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
        let mut sum = 0.0f64;
        let mut cnt = 0usize;
        for (i, gs) in g.samples.iter().enumerate() {
            if gs.surf == 3 && (gs.cell == room.at(1, 1) || gs.cell == room.at(2, 1)) {
                sum += lum_sum[i] / frames as f64;
                cnt += 1;
            }
        }
        assert!(cnt >= 50, "stub={add_stub}: too few interior ceiling samples ({cnt})");
        sum / cnt as f64
    };

    let lum_a = measure_interior(false);
    let lum_b = measure_interior(true);
    let ratio = lum_b / lum_a.max(1.0e-12);
    eprintln!("R7a test 2 (ultra_gi_sun): A={lum_a:.5}, B={lum_b:.5}, ratio={ratio:.4}");
    assert!(lum_a > 1.0e-4, "world A interior floor should receive GI bounce, got {lum_a}");
    assert!(ratio <= 0.75, "shadowed courtyard GI ratio {ratio:.4} > 0.75");
}

#[test]
fn reflection_through_turned_doorway_shadows_in_the_hit_chart() {
    let Some(ctx) = physical_context_or_skip("reflection_through_turned_doorway_shadows_in_the_hit_chart") else {
        return;
    };
    let mut b = WorldBuilder::new();
    // Room A is 4x3 so column 0..1 inner wall can be a solid mirror (never an open boundary edge).
    let a = b.euclidean_room(4, 3, 0.0, 6.0, FLOOR_MAT, mat::PLASTER, mat::SKY, true, 0);
    let br = b.euclidean_room(3, 3, 0.0, 6.0, FLOOR_MAT, mat::PLASTER, mat::SKY, true, 0);
    b.open_boundary(&a);
    b.open_boundary(&br);
    // Mirror wall on A's west interior seam x = 1 (facing +x into column 1).
    for y in 0..3 {
        b.set_kind(a.at(0, y), 0, EdgeKind::Wall);
        b.cell_mut(a.at(1, y)).wall_mat = mat::MIRROR;
    }
    // Quarter-turn Open link: A(3, 1) east (0) -> B(1, 0) south (3), unmirrored:
    // root +x -> B +y, root +y -> B -x.
    b.link_ex(a.at(3, 1), 0, br.at(1, 0), 3, EdgeKind::Open, false, 0.0);
    // Stub wall on B(1, 2)'s west edge (B's -x = root +y sun side).
    b.set_kind(br.at(1, 2), 2, EdgeKind::Wall);

    let elev = 45.0f32.to_radians();
    let sky = SkySettings {
        enabled: true,
        sun_dir: [0.0, elev.cos(), elev.sin()],
        sun_color: [1.0, 1.0, 1.0],
        sun_illuminance_lux: 100_000.0,
        ..SkySettings::default()
    };
    let world = b.finish(LevelMeta {
        name: "r7a_mirror_turned_portal".into(),
        geometry_mode: GeometryMode::NonEuclidean,
        sky,
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let mut baked = bake(&world, &BakeConfig::default());
    baked.ambient.fill([0.0; 4]);
    let gpu_cells = pack_cells(&world, &baked);

    let (w, h) = (256u32, 144u32);
    let cfg = RenderConfig {
        quality: RayQuality::High,
        upscale_mode: UpscaleMode::Bilinear,
        quality_preset: QualityPreset::NativeAA,
        output_size: (w, h),
        debug_view: DebugView::None,
        shading: ShadingModel::Physical,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(&ctx, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &gpu_cells);
    upload_overrides(&ctx, &mut r, &[(FLOOR_MAT, 0.5, 1.0)]);

    // Camera in A(2, 1) looking straight at mirror x = 1.06 (-x), pitched -11 deg so the mirror
    // reflects through A(2,1) -> A(3,1) -> B(1,0) -> B(1,1) and B(1,2).
    let cam =
        Camera { cell: a.at(2, 1), pos: [0.3, 0.5, 1.2], yaw: PI, pitch: -11.0f32.to_radians(), ..Camera::default() };
    let cam_world = [2.3f32, 1.5, 1.2];
    let mirror_x = 1.0 + WALL_T;
    let post = manual_exposure(14.0);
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

    // Unfolded x along reflected +x ray: A(1,1)=[1,2], A(2,1)=[2,3], A(3,1)=[3,4], B(1,0)=[4,5],
    // B(1,1)=[5,6], B(1,2)=[6,7].
    let mut b11_sum = 0.0f64;
    let mut b11_cnt = 0usize;
    let mut b12_sum = 0.0f64;
    let mut b12_cnt = 0usize;
    for (i, gs) in g.samples.iter().enumerate() {
        if gs.surf != GBufferSample::SURF_WALL || gs.cell != a.at(1, 1) || gs.index != 2 {
            continue;
        }
        let hit_w = [1.0 + gs.pos[0], 1.0 + gs.pos[1], gs.pos[2]];
        let d_in = [hit_w[0] - cam_world[0], hit_w[1] - cam_world[1], hit_w[2] - cam_world[2]];
        if d_in[2] >= -1.0e-4 {
            continue;
        }
        let s = -hit_w[2] / d_in[2];
        let fx = mirror_x + (-d_in[0]) * s;
        let fy = hit_w[1] + d_in[1] * s;
        if !(1.15..=1.85).contains(&fy) {
            continue;
        }
        let lum = lum_sum[i] / frames as f64;
        if (5.15..=5.85).contains(&fx) {
            b11_sum += lum;
            b11_cnt += 1;
        } else if (6.15..=6.85).contains(&fx) {
            b12_sum += lum;
            b12_cnt += 1;
        }
    }
    assert!(b11_cnt >= 15 && b12_cnt >= 15, "insufficient reflected portal px: b11={b11_cnt}, b12={b12_cnt}");
    let l11 = b11_sum / b11_cnt as f64;
    let l12 = b12_sum / b12_cnt as f64;
    let ratio = l12 / l11.max(1.0e-12);
    eprintln!(
        "R7a test 3 (mirror_turned_portal): refl_B(1,1)={l11:.5} ({b11_cnt} px), refl_B(1,2)={l12:.5} ({b12_cnt} px), ratio={ratio:.4}"
    );
    assert!(l11 > 1.0e-4, "reflected B(1,1) should be sunlit, got {l11}");
    assert!(ratio <= 0.30, "reflected B(1,2) not shadowed in hit chart: ratio={ratio:.4} > 0.30");
}

#[test]
fn slot_escapes_and_limits() {
    let Some(ctx) = physical_context_or_skip("slot_escapes_and_limits") else {
        return;
    };
    let mut b = WorldBuilder::new();
    // 56x5 closed roofed corridor (ceil 12.0 so floor reflections run past 32 cells without
    // hitting ceiling, side walls, or far end wall), Light::On every 4 cells.
    let p = b.euclidean_room(56, 5, 0.0, 12.0, FLOOR_MAT, mat::PLASTER, mat::CEIL_TILE, false, 0);
    for x in (0..56).step_by(4) {
        b.cell_mut(p.at(x, 2)).light = Light::On;
    }
    let sky = SkySettings { enabled: false, ..SkySettings::default() };
    let world = b.finish(LevelMeta {
        name: "r7a_corridor_escapes".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky,
        fog_color: [0.3, 0.35, 0.4],
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let baked = bake(&world, &BakeConfig::default());
    let gpu_cells = pack_cells(&world, &baked);

    let (w, h) = (256u32, 144u32);
    let cfg = RenderConfig {
        quality: RayQuality::High,
        upscale_mode: UpscaleMode::Bilinear,
        quality_preset: QualityPreset::NativeAA,
        output_size: (w, h),
        debug_view: DebugView::None,
        shading: ShadingModel::Physical,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(&ctx, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &gpu_cells);
    upload_overrides(&ctx, &mut r, &[(FLOOR_MAT, 0.5, 0.1)]);

    let cam = Camera {
        cell: p.at(0, 2),
        pos: [0.5, 0.5, 0.35],
        yaw: 0.0,
        pitch: -0.05,
        fov_y: 35.0f32.to_radians(),
        ..Camera::default()
    };
    let post = manual_exposure(9.0);

    let _ = render_frames(&ctx, &mut r, 4, |reset| FrameScene {
        world: Some(&world),
        camera: cam,
        sky,
        fog_color: [0.3, 0.35, 0.4],
        fog_density: 0.0,
        post,
        reset_history: reset,
        ..FrameScene::default()
    });
    let lt_clear = read_light_targets(&ctx, &r);
    let res_clear = read_resolved_linear(&ctx, &r);
    let g = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");

    for (i, px) in lt_clear.spec.iter().enumerate() {
        for &c in &px[0..3] {
            assert!(c.is_finite() && c >= 0.0, "clear spec px {i} invalid: {px:?}");
        }
        assert!(px[3].is_finite(), "clear spec.a px {i} non-finite: {}", px[3]);
    }
    for (i, px) in res_clear.iter().enumerate() {
        assert!(px.iter().all(|v| v.is_finite()), "clear resolved px {i} non-finite: {px:?}");
    }

    let mut floor_cnt = 0usize;
    let mut escape_indices = Vec::new();
    for (i, gs) in g.samples.iter().enumerate() {
        if gs.surf == GBufferSample::SURF_FLOOR {
            floor_cnt += 1;
            if (lt_clear.spec[i][3] - 32.0).abs() < 1.0e-3 {
                escape_indices.push(i);
            }
        }
    }
    let esc_frac = escape_indices.len() as f64 / floor_cnt.max(1) as f64;

    // Walk cost check: jobs_cut_short[5] < 0.05.
    let mut wc_cfg = cfg;
    wc_cfg.debug_view = DebugView::WalkCost;
    let mut r_wc = renderer_for(&ctx, wc_cfg);
    r_wc.upload_cells(&ctx.device, &ctx.queue, &gpu_cells);
    upload_overrides(&ctx, &mut r_wc, &[(FLOOR_MAT, 0.5, 0.1)]);
    let _ = render_frames(&ctx, &mut r_wc, 1, |reset| FrameScene {
        world: Some(&world),
        camera: cam,
        sky,
        fog_color: [0.3, 0.35, 0.4],
        fog_density: 0.0,
        post,
        reset_history: reset,
        ..FrameScene::default()
    });
    let wc_rep = r_wc.read_walk_cost(&ctx.device, &ctx.queue);

    // Same corridor with fog_density = 0.05: under physical height fog (R23), indoor fog
    // (`openness = 0`) only absorbs (no sky in-scatter), so indoor SURF_MISS escapes stay dark
    // and finite while long reflected hits along the corridor are attenuated by transmittance.
    let _ = render_frames(&ctx, &mut r, 4, |reset| FrameScene {
        world: Some(&world),
        camera: cam,
        sky,
        fog_color: [0.3, 0.35, 0.4],
        fog_density: 0.05,
        post,
        reset_history: reset,
        ..FrameScene::default()
    });
    let lt_fog = read_light_targets(&ctx, &r);
    let mut clear_esc_lum = 0.0f64;
    let mut fog_esc_lum = 0.0f64;
    for &i in &escape_indices {
        assert!(lt_fog.spec[i][0..3].iter().all(|v| v.is_finite() && *v >= 0.0), "fog spec px {i} invalid");
        clear_esc_lum += f64::from(phys_luminance([lt_clear.spec[i][0], lt_clear.spec[i][1], lt_clear.spec[i][2]]));
        fog_esc_lum += f64::from(phys_luminance([lt_fog.spec[i][0], lt_fog.spec[i][1], lt_fog.spec[i][2]]));
    }
    if !escape_indices.is_empty() {
        clear_esc_lum /= escape_indices.len() as f64;
        fog_esc_lum /= escape_indices.len() as f64;
    }
    let mut clear_hit_lum = 0.0f64;
    let mut fog_hit_lum = 0.0f64;
    let mut hit_cnt = 0usize;
    for (i, gs) in g.samples.iter().enumerate() {
        let d = lt_clear.spec[i][3];
        if gs.surf == GBufferSample::SURF_FLOOR && (2.0..31.5).contains(&d) {
            clear_hit_lum += f64::from(phys_luminance([lt_clear.spec[i][0], lt_clear.spec[i][1], lt_clear.spec[i][2]]));
            fog_hit_lum += f64::from(phys_luminance([lt_fog.spec[i][0], lt_fog.spec[i][1], lt_fog.spec[i][2]]));
            hit_cnt += 1;
        }
    }
    if hit_cnt > 0 {
        clear_hit_lum /= hit_cnt as f64;
        fog_hit_lum /= hit_cnt as f64;
    }

    eprintln!(
        "R7a test 4 (escapes): floor={floor_cnt}, escapes={} ({:.1}%), cut5={:.4}, \
         clear_esc_spec={clear_esc_lum:.6}, fog_esc_spec={fog_esc_lum:.6}, \
         hit_cnt={hit_cnt}, clear_hit_spec={clear_hit_lum:.6}, fog_hit_spec={fog_hit_lum:.6}",
        escape_indices.len(),
        esc_frac * 100.0,
        wc_rep.jobs_cut_short[5],
    );
    assert!(esc_frac >= 0.05, "too few 32-cell floor escapes: {:.2}% < 5%", esc_frac * 100.0);
    assert!(wc_rep.jobs_cut_short[5] < 0.05, "job 5 cut ratio {:.4} >= 0.05", wc_rep.jobs_cut_short[5]);
    assert!(
        fog_esc_lum <= clear_esc_lum + 1.0e-4,
        "indoor fogged escape spec {fog_esc_lum:.6} should stay dark (clear {clear_esc_lum:.6})"
    );
    assert!(
        hit_cnt > 0 && fog_hit_lum < clear_hit_lum * 0.90,
        "indoor fog should attenuate corridor reflected hits (clear={clear_hit_lum:.6}, fog={fog_hit_lum:.6})"
    );
}

#[test]
fn unlisted_panel_reaches_gi() {
    let Some(ctx) = physical_context_or_skip("unlisted_panel_reaches_gi") else {
        return;
    };
    let mut b = WorldBuilder::new();
    let a = b.euclidean_room(2, 2, 0.0, 1.5, FLOOR_MAT, WALL_MAT, mat::CEIL_TILE, false, 0);
    let br = b.euclidean_room(2, 2, 0.0, 1.5, FLOOR_MAT, WALL_MAT, mat::CEIL_TILE, false, 0);
    b.link(a.at(1, 0), 0, br.at(0, 0), 2, EdgeKind::Open);
    b.cell_mut(a.at(0, 0)).light = Light::On;

    let sky = SkySettings { enabled: false, ..SkySettings::default() };
    let world = b.finish(LevelMeta {
        name: "r7a_unlisted_panel".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky,
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let mut baked1 = bake(&world, &BakeConfig::default());
    baked1.ambient.fill([0.0; 4]);
    let panel_cell = a.at(0, 0);
    let b00 = br.at(0, 0) as usize;
    assert!(baked1.lights[b00].iter().any(|l| l.src == panel_cell), "B(0,0) must list A(0,0)'s panel in World 1");

    let mut baked2 = baked1.clone();
    for y in 0..2 {
        for x in 0..2 {
            let ci = br.at(x, y) as usize;
            for l in &mut baked2.lights[ci] {
                if l.src == panel_cell {
                    *l = LightRef::NONE;
                }
            }
        }
    }
    let cells1 = pack_cells(&world, &baked1);
    let cells2 = pack_cells(&world, &baked2);

    let cam = Camera { cell: br.at(0, 0), pos: [0.45, 0.5, 1.2], yaw: PI, pitch: -FRAC_PI_2, ..Camera::default() };
    let post = manual_exposure(9.0);

    let measure = |gpu_cells: &[manifold_core::gpu::GpuCell], quality: RayQuality| -> f64 {
        let (w, h) = (256u32, 144u32);
        let cfg = RenderConfig {
            quality,
            denoise: Denoise::Raw,
            upscale_mode: UpscaleMode::Bilinear,
            quality_preset: QualityPreset::NativeAA,
            output_size: (w, h),
            debug_view: DebugView::None,
            shading: ShadingModel::Physical,
            ..RenderConfig::default()
        };
        let mut r = renderer_for(&ctx, cfg);
        r.set_probe_updates(false);
        r.upload_cells(&ctx.device, &ctx.queue, gpu_cells);
        upload_overrides(&ctx, &mut r, &[(FLOOR_MAT, 0.5, 1.0), (WALL_MAT, 0.05, 1.0)]);

        let (rw, rh) = r.render_size();
        let frames = 64usize;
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
        let mut sum = 0.0f64;
        let mut cnt = 0usize;
        for (i, gs) in g.samples.iter().enumerate() {
            if gs.surf == GBufferSample::SURF_FLOOR
                && gs.cell == br.at(0, 0)
                && (0.15..=0.75).contains(&gs.pos[0])
                && (0.20..=0.80).contains(&gs.pos[1])
            {
                sum += lum_sum[i] / frames as f64;
                cnt += 1;
            }
        }
        assert!(cnt >= 30, "too few B(0,0) floor pixels: {cnt}");
        sum / cnt as f64
    };

    let w1_high = measure(&cells1, RayQuality::High);
    let w1_ultra = measure(&cells1, RayQuality::Ultra);
    let w2_ultra = measure(&cells2, RayQuality::Ultra);
    let w2_rel = (w2_ultra - w1_ultra).abs() / w1_ultra.max(1.0e-12);
    let double_ratio = w1_ultra / w1_high.max(1.0e-12);
    eprintln!(
        "R7a test 5 (unlisted_panel): W1_high={w1_high:.5}, W1_ultra={w1_ultra:.5}, W2_ultra={w2_ultra:.5}, W2_vs_W1_rel={w2_rel:.4}, W1_ultra/high={double_ratio:.4}"
    );
    assert!(w1_high > 1.0e-4, "World 1 High should see A's panel, got {w1_high}");
    assert!(w2_rel <= 0.15, "World 2 Ultra differs from World 1 Ultra by {:.1}% (> 15%)", w2_rel * 100.0);
    assert!(double_ratio <= 1.40, "World 1 Ultra/High ratio {double_ratio:.4} > 1.40 (panel double-counted)");
}
