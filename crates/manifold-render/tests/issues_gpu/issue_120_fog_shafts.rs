//! Issue #120: the physical fog's sun glow was never shadowed, so haze glowed in deep shade and
//! there were no light shafts.
//!
//! A walled courtyard under open sky, with the sun 30 degrees up in the east: the east wall
//! (4 cells high) shades the fog for about 6 cells west of it. The fog-shafts pass must find that
//! fog in shadow, the resolved picture must lose the fog's sun glow there and keep it in the
//! open, and every case the pass is gated off must render exactly as before.

use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::gpu::pack_cells;
use manifold_core::view::Camera;
use manifold_core::world::{GeometryMode, LevelMeta};
use manifold_core::{SkyModel, SkySettings};
use manifold_light::{BakeConfig, bake};
use manifold_render::shading::{fog_shafts_shader_source, light_layout_entries, resolve_shader_source_for};
use manifold_render::test_support::{
    manual_exposure, physical_context_or_skip, read_resolved_linear, render_frames, renderer_for,
};
use manifold_render::{
    FrameScene, GpuContext, QualityPreset, RayQuality, RenderConfig, Renderer, ShadingModel, UpscaleMode,
};

use crate::foliage_scene;

const SIZE: u32 = 128;
const FOG_DENSITY: f32 = 0.12;
const SUN_ELEVATION_DEG: f32 = 30.0;

fn dir_from_el_az(el_deg: f32, az_deg: f32) -> [f32; 3] {
    let el = el_deg.to_radians();
    let az = az_deg.to_radians();
    [el.cos() * az.cos(), el.cos() * az.sin(), el.sin()]
}

fn luminance(c: [f32; 4]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

/// A 12 x 12 courtyard open to the sky; its edge walls stand 4 cells high.
fn walled_courtyard() -> manifold_core::World {
    let mut wb = WorldBuilder::new();
    let _ = wb.euclidean_room(12, 12, 0.0, 4.0, mat::CONCRETE, mat::PLASTER, mat::SKY, true, 0);
    wb.finish(LevelMeta {
        name: "issue_120_walled_courtyard".into(),
        geometry_mode: GeometryMode::Euclidean,
        ..LevelMeta::default()
    })
}

fn config(quality: RayQuality, fog_shafts: bool) -> RenderConfig {
    RenderConfig {
        output_size: (SIZE, SIZE),
        upscale_mode: UpscaleMode::Bilinear,
        quality_preset: QualityPreset::NativeAA,
        shading: ShadingModel::Physical,
        quality,
        fog_shafts,
        ..RenderConfig::default()
    }
}

fn renderer(ctx: &GpuContext, world: &manifold_core::World, cfg: RenderConfig) -> Renderer {
    let mut r = renderer_for(ctx, cfg);
    let baked = bake(world, &BakeConfig::default());
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(world, &baked));
    r
}

/// The sun in the east (+x), `SUN_ELEVATION_DEG` up, with a sun glow of `phase_g`.
fn hazy_sky(phase_g: f32) -> SkySettings {
    let mut sky = SkySettings {
        enabled: true,
        model: SkyModel::Physical,
        sun_dir: dir_from_el_az(SUN_ELEVATION_DEG, 0.0),
        ..SkySettings::default()
    };
    sky.height_fog.phase_g = phase_g;
    sky
}

fn shoot(
    ctx: &GpuContext,
    r: &mut Renderer,
    world: &manifold_core::World,
    cam: Camera,
    sky: SkySettings,
) -> Vec<[f32; 4]> {
    let _ = render_frames(ctx, r, 6, |reset| FrameScene {
        camera: cam,
        world: Some(world),
        sky,
        fog_density: FOG_DENSITY,
        post: manual_exposure(13.0),
        reset_history: reset,
        ..FrameScene::default()
    });
    let px = read_resolved_linear(ctx, r);
    assert_eq!(px.len(), (SIZE * SIZE) as usize);
    assert!(px.iter().all(|p| p.iter().all(|v| v.is_finite())), "the frame must be finite");
    px
}

/// Mean luminance of rows `rows` of a `width`-wide picture.
fn mean_rows(px: &[[f32; 4]], width: u32, rows: std::ops::Range<u32>) -> f32 {
    let span = &px[(rows.start * width) as usize..(rows.end * width) as usize];
    span.iter().map(|p| luminance(*p)).sum::<f32>() / (span.len() as f32)
}

/// Mean of rows `rows` of the quarter-resolution fog-shafts target.
fn mean_lit(lit: &[f32], width: u32, rows: std::ops::Range<u32>) -> f32 {
    let span = &lit[(rows.start * width) as usize..(rows.end * width) as usize];
    span.iter().sum::<f32>() / (span.len() as f32)
}

/// 1.5 cells from the east wall, in its shade, looking east at it and towards the sun: every view
/// ray runs through shaded fog, and the forward-scattered sun glow is strong.
fn shaded_camera() -> Camera {
    Camera { cell: 6 * 12 + 10, pos: [0.5, 0.5, 0.6], yaw: 0.0, pitch: 0.0, ..Camera::default() }
}

/// Near the west wall, in full sun, looking east and down at the floor close by: the lower half
/// of the view runs through sunlit fog only (the shade begins about 6 cells further east).
fn sunlit_camera() -> Camera {
    Camera { cell: 6 * 12 + 2, pos: [0.5, 0.5, 0.8], yaw: 0.0, pitch: -0.55, ..Camera::default() }
}

#[test]
fn fog_shafts_module_validates_and_binds_like_the_light_pass() {
    let _gpu = crate::gpu_lock();
    let src = fog_shafts_shader_source();
    let module = naga::front::wgsl::parse_str(&src).expect("the fog-shafts module must parse");
    let mut validator =
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty());
    validator.validate(&module).expect("the fog-shafts module must validate");
    let names: Vec<&str> = module.entry_points.iter().map(|e| e.name.as_str()).collect();
    assert!(names.contains(&"vs_fog_shafts") && names.contains(&"fs_fog_shafts"), "{names:?}");
    // One state-machine ray-walk loop per entry point (AGENTS.md section 5).
    assert_eq!(src.matches("loop_i < SHAFT_LOOP_BOUND").count(), 1);

    // Every binding the module declares is a physical light-pass binding of the same kind, so
    // the pass can share the light pass's resources, except its own history texture at 32.
    let light: std::collections::BTreeMap<u32, wgpu::BindingType> =
        light_layout_entries(ShadingModel::Physical).into_iter().map(|e| (e.binding, e.ty)).collect();
    for (_, gv) in module.global_variables.iter() {
        let Some(rb) = &gv.binding else { continue };
        assert_eq!(rb.group, 0);
        let is_image = matches!(module.types[gv.ty].inner, naga::TypeInner::Image { .. });
        let is_sampler = matches!(module.types[gv.ty].inner, naga::TypeInner::Sampler { .. });
        if rb.binding >= 32 {
            assert_eq!((rb.binding, is_image), (32, true), "only the history texture lies above the light bindings");
            continue;
        }
        let ty = light.get(&rb.binding).unwrap_or_else(|| panic!("binding {} is not a light binding", rb.binding));
        match ty {
            wgpu::BindingType::Texture { .. } | wgpu::BindingType::StorageTexture { .. } => {
                assert!(is_image, "binding {}", rb.binding)
            }
            wgpu::BindingType::Sampler(_) => assert!(is_sampler, "binding {}", rb.binding),
            wgpu::BindingType::Buffer { .. } => assert!(!is_image && !is_sampler, "binding {}", rb.binding),
            other => panic!("unexpected light binding type {other:?}"),
        }
    }

    // The physical resolve reads the target and shadows the glow with it.
    let resolve = resolve_shader_source_for(ShadingModel::Physical);
    assert!(resolve.contains("t_fog_shafts") && resolve.contains("fog_apply_vis"));
}

#[test]
fn fog_in_the_shade_loses_its_sun_glow() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = physical_context_or_skip("fog_in_the_shade_loses_its_sun_glow") else { return };
    let world = walled_courtyard();
    let q = SIZE / 4;

    // In the shade. The pass finds the fog along every view ray in shadow.
    let mut on = renderer(&ctx, &world, config(RayQuality::High, true));
    let shaded_on = shoot(&ctx, &mut on, &world, shaded_camera(), hazy_sky(0.7));
    assert!(on.fog_shafts_ran());
    let (w, h, lit) = on.read_fog_shafts(&ctx.device, &ctx.queue).expect("the pass ran");
    assert_eq!((w, h), (q, q));
    let shade_lit = mean_lit(&lit, w, 0..h);
    let mut off = renderer(&ctx, &world, config(RayQuality::High, false));
    let shaded_off = shoot(&ctx, &mut off, &world, shaded_camera(), hazy_sky(0.7));
    assert!(!off.fog_shafts_ran());
    let mut none = renderer(&ctx, &world, config(RayQuality::High, false));
    let shaded_no_glow = shoot(&ctx, &mut none, &world, shaded_camera(), hazy_sky(0.0));

    // The sun glow the fog adds to the picture, with and without shafts (`fog_shafts: false` is
    // the renderer as it was before the pass existed). A little of it comes from secondary rays
    // (GI on the wall), which the pass does not shadow: measured 5 % left, bound 20 %.
    let base = mean_rows(&shaded_no_glow, SIZE, 0..SIZE);
    let glow_off = mean_rows(&shaded_off, SIZE, 0..SIZE) - base;
    let glow_on = mean_rows(&shaded_on, SIZE, 0..SIZE) - base;
    eprintln!("shade: lit {shade_lit:.3}, base {base:.4}, glow without shafts {glow_off:.4}, with {glow_on:.4}");
    assert!(shade_lit < 0.1, "fog in the wall's shadow is {shade_lit} lit");
    assert!(glow_off > 0.3 * base, "without shafts the shaded fog glows: {glow_off} over {base}");
    assert!(glow_on < 0.2 * glow_off, "with shafts the shaded fog keeps {glow_on} of a glow of {glow_off}");

    // In the open the glow stays: lower half of the view, all of it sunlit fog.
    let mut on = renderer(&ctx, &world, config(RayQuality::High, true));
    let sun_on = shoot(&ctx, &mut on, &world, sunlit_camera(), hazy_sky(0.7));
    let (w, h, lit) = on.read_fog_shafts(&ctx.device, &ctx.queue).expect("the pass ran");
    let open_lit = mean_lit(&lit, w, h / 2..h);
    let mut off = renderer(&ctx, &world, config(RayQuality::High, false));
    let sun_off = shoot(&ctx, &mut off, &world, sunlit_camera(), hazy_sky(0.7));
    let mut none = renderer(&ctx, &world, config(RayQuality::High, false));
    let sun_no_glow = shoot(&ctx, &mut none, &world, sunlit_camera(), hazy_sky(0.0));
    let lower = SIZE / 2..SIZE;
    let base = mean_rows(&sun_no_glow, SIZE, lower.clone());
    let glow_on = mean_rows(&sun_on, SIZE, lower.clone()) - base;
    let glow_off = mean_rows(&sun_off, SIZE, lower) - base;
    eprintln!("open: lit {open_lit:.3}, base {base:.4}, glow without shafts {glow_off:.4}, with {glow_on:.4}");
    assert!(open_lit > 0.95, "sunlit fog is {open_lit} lit");
    assert!(glow_off > 0.05 * base, "the sunlit fog glows: {glow_off} over {base}");
    assert!((glow_on / glow_off - 1.0).abs() < 0.02, "sunlit glow {glow_on} with shafts, {glow_off} without");
}

/// The same courtyard in two 6 x 12 halves glued along the middle: with `turned`, east edge to
/// east edge, so the east half is turned 180 degrees against the west half (the camera's chart);
/// otherwise through a mirrored seam (`flip`) pairing rows `y` and `11 - y`, so the east half is
/// mirrored north to south. The courtyard is symmetric both ways, so either is a copy of
/// [`walled_courtyard`] in which every view ray east of the middle crosses the seam.
fn seamed_courtyard(turned: bool) -> manifold_core::World {
    use manifold_core::world::EdgeKind;
    let mut wb = WorldBuilder::new();
    let west = wb.euclidean_room(6, 12, 0.0, 4.0, mat::CONCRETE, mat::PLASTER, mat::SKY, true, 0);
    let east = wb.euclidean_room(6, 12, 0.0, 4.0, mat::CONCRETE, mat::PLASTER, mat::SKY, true, 0);
    for y in 0..12 {
        if turned {
            wb.link(west.at(5, y), 0, east.at(5, 11 - y), 0, EdgeKind::Open);
        } else {
            wb.link_ex(west.at(5, y), 0, east.at(0, 11 - y), 2, EdgeKind::Open, true, 0.0);
        }
    }
    wb.finish(LevelMeta {
        name: "issue_120_seamed_courtyard".into(),
        geometry_mode: GeometryMode::NonEuclidean,
        ..LevelMeta::default()
    })
}

#[test]
fn fog_shafts_follow_turned_and_mirrored_seams() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = physical_context_or_skip("fog_shafts_follow_turned_and_mirrored_seams") else { return };
    // Near the west wall looking east: the fog near the camera is in sun, the fog in front of the
    // east wall (beyond the seam) is in its shade.
    let shafts = |world: &manifold_core::World, cell: u32, sky: SkySettings| -> Vec<f32> {
        let cam = Camera { cell, pos: [0.5, 0.5, 0.6], yaw: 0.0, pitch: 0.0, ..Camera::default() };
        let mut r = renderer(&ctx, world, config(RayQuality::High, true));
        let _ = shoot(&ctx, &mut r, world, cam, sky);
        r.read_fog_shafts(&ctx.device, &ctx.queue).expect("the pass ran").2
    };
    // A sun off the courtyard's axis (30 degrees north of east) for the mirror, so a sun that is
    // not mirrored into the far half's chart casts its shadows elsewhere.
    let mut skew_sky = hazy_sky(0.7);
    skew_sky.sun_dir = dir_from_el_az(SUN_ELEVATION_DEG, 30.0);
    for (name, turned, sky) in [("turned", true, hazy_sky(0.7)), ("mirrored", false, skew_sky)] {
        let plain = shafts(&walled_courtyard(), 6 * 12 + 1, sky);
        let seamed = shafts(&seamed_courtyard(turned), 6 * 6 + 1, sky);
        let shaded = plain.iter().filter(|v| **v < 0.75).count();
        let diff = plain.iter().zip(&seamed).map(|(a, b)| (a - b).abs()).sum::<f32>() / (plain.len() as f32);
        eprintln!("{name} seam: {shaded} of {} texels partly shaded, mean difference {diff:.4}", plain.len());
        assert!(shaded * 8 >= plain.len(), "{name}: the view must hold shaded fog: {shaded} of {}", plain.len());
        // Leg 1 must cross the seam like the primary ray, and leg 2 must carry the sun into the
        // far half's chart; otherwise the east wall's shade lands elsewhere.
        assert!(diff < 0.03, "{name}: the seamed courtyard's shafts differ from the plain one's by {diff}");
    }
}

#[test]
fn fog_shafts_settle_over_frames_and_restart_on_a_reset() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = physical_context_or_skip("fog_shafts_settle_over_frames_and_restart_on_a_reset") else { return };
    // Alpha-card trees against a low sun: every shadow ray is a coin toss through leaves.
    let (world, _patch, reg, placements, cam) = foliage_scene::thirty_tree_yard();
    let frame = reg.build_gpu_frame(&world, &placements);
    let mut sky = SkySettings { model: SkyModel::Physical, sun_dir: dir_from_el_az(20.0, 0.0), ..world.meta.sky };
    sky.height_fog.phase_g = 0.7;
    let mut r = renderer_for(&ctx, RenderConfig { output_size: (256, 144), ..config(RayQuality::High, true) });
    r.upload_cells(
        &ctx.device,
        &ctx.queue,
        &pack_cells(&world, &manifold_core::gpu::LightBake::flat(world.len(), 0.5)),
    );
    r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);
    let mut shafts_after = |reset: bool| -> Vec<f32> {
        let _ = render_frames(&ctx, &mut r, 1, |_| FrameScene {
            world: Some(&world),
            camera: cam,
            meshes: Some(&frame),
            sky,
            fog_density: 0.05,
            post: manual_exposure(14.5),
            reset_history: reset,
            ..FrameScene::default()
        });
        r.read_fog_shafts(&ctx.device, &ctx.queue).expect("the pass ran").2
    };
    let change = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum::<f32>() / (a.len() as f32);
    let mut prev = shafts_after(true);
    for _ in 0..15 {
        prev = shafts_after(false);
    }
    // A still camera: the history carries over, so a frame changes the picture only a little.
    let settled = shafts_after(false);
    let still = change(&prev, &settled);
    // A reset drops the history: the frame is this frame's few rays alone.
    let fresh = change(&settled, &shafts_after(true));
    eprintln!("history: frame-to-frame change {still:.4} with a still camera, {fresh:.4} after a reset");
    assert!(fresh > 0.01, "the low-sun tree yard must give noisy single-frame shafts: {fresh}");
    // Without a history both are the same size; measured about a third with it.
    assert!(still < 0.5 * fresh, "a still camera changes the shafts by {still}, a reset by {fresh}");
}

#[test]
fn gated_off_frames_are_unchanged() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = physical_context_or_skip("gated_off_frames_are_unchanged") else { return };
    let world = walled_courtyard();
    let bytes = |cfg: RenderConfig, sky: SkySettings, density: f32| -> (Vec<u8>, bool) {
        let mut r = renderer(&ctx, &world, cfg);
        let out = render_frames(&ctx, &mut r, 3, |reset| FrameScene {
            camera: shaded_camera(),
            world: Some(&world),
            sky,
            fog_density: density,
            post: manual_exposure(13.0),
            reset_history: reset,
            ..FrameScene::default()
        });
        (out, r.fog_shafts_ran())
    };
    // No sun glow, no fog, low quality, sun below the horizon: the pass does not run, and the
    // picture is the same whether `fog_shafts` is on or off.
    let mut night = hazy_sky(0.7);
    night.sun_dir = dir_from_el_az(-20.0, 0.0);
    // Physical fog with a density of its own (`height_fog.density`): the pass follows it, not
    // the stylised `fog_density`.
    let mut own_off = hazy_sky(0.7);
    own_off.height_fog.density = Some(0.0);
    for (name, quality, sky, density) in [
        ("no glow", RayQuality::High, hazy_sky(0.0), FOG_DENSITY),
        ("no fog", RayQuality::High, hazy_sky(0.7), 0.0),
        ("no physical fog", RayQuality::High, own_off, FOG_DENSITY),
        ("low quality", RayQuality::Low, hazy_sky(0.7), FOG_DENSITY),
        ("sun down", RayQuality::High, night, FOG_DENSITY),
    ] {
        let (with, ran) = bytes(config(quality, true), sky, density);
        assert!(!ran, "{name}: the pass must not run");
        let (without, _) = bytes(config(quality, false), sky, density);
        assert_eq!(with, without, "{name}: gated-off output must not depend on the setting");
    }
    let (_, ran) = bytes(config(RayQuality::High, true), hazy_sky(0.7), FOG_DENSITY);
    assert!(ran, "fog with a glow under a risen sun at High quality runs the pass");
    let mut own_on = hazy_sky(0.7);
    own_on.height_fog.density = Some(FOG_DENSITY);
    let (_, ran) = bytes(config(RayQuality::High, true), own_on, 0.0);
    assert!(ran, "physical fog of its own density runs the pass without a stylised fog_density");
}

/// The sun low in the north-east: a wall of unlimited height along a world's north edge shades
/// everything a few cells south of it.
fn north_east_sky(phase_g: f32) -> SkySettings {
    SkySettings { sun_dir: dir_from_el_az(10.0, 50.0), ..hazy_sky(phase_g) }
}

/// A 170 x 24 open-sky valley whose floor falls half a cell per cell eastward, so rays looking
/// down it run out of the view range (far misses) instead of meeting the ground; and a camera two
/// and a half cells from its north wall, looking east down the valley.
fn falling_valley() -> (manifold_core::World, Camera) {
    let (w, h) = (170u32, 24u32);
    let mut wb = WorldBuilder::new();
    let patch = wb.euclidean_room(w, h, 0.0, 4.0, mat::CONCRETE, mat::PLASTER, mat::SKY, true, 0);
    let heights: Vec<f32> = (0..=h).flat_map(|_| (0..=w).map(|i| -0.5 * i as f32)).collect();
    wb.set_floor_heights(&patch, &heights).expect("valid heights");
    let world = wb.finish(LevelMeta {
        name: "issue_120_falling_valley".into(),
        geometry_mode: GeometryMode::Euclidean,
        ..LevelMeta::default()
    });
    let cam = Camera { cell: patch.at(1, 21), pos: [0.5, 0.5, -0.15], yaw: 0.0, pitch: -0.2, ..Camera::default() };
    (world, cam)
}

/// Mean sun glow (luminance with a glow less without one) the fog adds to the pixels `pick`
/// selects from the G-buffer, with and without shafts: `(with, without, pixels)`.
fn far_glow(
    ctx: &GpuContext,
    world: &manifold_core::World,
    cells: &[manifold_core::gpu::GpuCell],
    cam: Camera,
    pick: impl Fn(&manifold_render::GBufferSample) -> bool,
) -> (f32, f32, usize) {
    let render = |shafts: bool, phase_g: f32| -> (Vec<[f32; 4]>, Renderer) {
        let mut r = renderer_for(ctx, config(RayQuality::High, shafts));
        r.upload_cells(&ctx.device, &ctx.queue, cells);
        let px = shoot(ctx, &mut r, world, cam, north_east_sky(phase_g));
        (px, r)
    };
    let (on, r) = render(true, 0.7);
    assert!(r.fog_shafts_ran());
    let g = r.read_gbuffer(&ctx.device, &ctx.queue).expect("a frame was drawn");
    let picked: Vec<usize> = (0..g.samples.len()).filter(|&i| pick(&g.samples[i])).collect();
    let (off, _) = render(false, 0.7);
    let (none, _) = render(false, 0.0);
    let mean = |px: &[[f32; 4]]| picked.iter().map(|&i| luminance(px[i])).sum::<f32>() / (picked.len().max(1) as f32);
    (mean(&on) - mean(&none), mean(&off) - mean(&none), picked.len())
}

// Review of #120: far misses (rays that run out of the view range, here down a long valley whose
// floor falls away) get their fog in the light pass. In the shade of the world's north wall the
// fog along them must lose its sun glow too, not only the fog in front of surfaces.
#[test]
fn far_misses_in_the_shade_lose_their_sun_glow() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = physical_context_or_skip("far_misses_in_the_shade_lose_their_sun_glow") else { return };
    let (world, cam) = falling_valley();
    let cells = pack_cells(&world, &manifold_core::gpu::LightBake::flat(world.len(), 0.5));
    let (glow_on, glow_off, n) = far_glow(&ctx, &world, &cells, cam, |s| s.surf == 0);
    eprintln!("far misses: {n} pixels, sun glow without shafts {glow_off:.4}, with {glow_on:.4}");
    assert!(n >= 200, "the view must hold far misses: {n}");
    assert!(glow_off > 0.0, "without shafts the misses' fog glows: {glow_off}");
    assert!(glow_on < 0.35 * glow_off, "with shafts the shaded misses keep {glow_on} of a glow of {glow_off}");
}

// Review of #120: sky below the horizon past an open world's edge is fogged out to the view range
// in the light pass. The fog inside the world (here in the shade of the north wall) must lose its
// sun glow, the fog past the edge keeps it.
#[test]
fn low_sky_past_an_open_edge_loses_the_glow_of_the_shaded_fog() {
    let _gpu = crate::gpu_lock();
    use manifold_core::consts::flag;
    let Some(ctx) = physical_context_or_skip("low_sky_past_an_open_edge_loses_the_glow_of_the_shaded_fog") else {
        return;
    };
    let mut wb = WorldBuilder::new();
    let patch = wb.euclidean_room(20, 20, 0.0, 4.0, mat::CONCRETE, mat::PLASTER, mat::SKY, true, 0);
    // Only the east edge is the open world's edge; the others keep their walls.
    for y in 0..20 {
        for x in 0..20 {
            let edge = if x == 19 { flag::OPEN_BOUNDARY_EDGE0 } else { 0 };
            wb.cell_mut(patch.at(x, y)).flags |= flag::OPEN_BOUNDARY | edge;
        }
    }
    let world = wb.finish(LevelMeta {
        name: "issue_120_east_open_courtyard".into(),
        geometry_mode: GeometryMode::Euclidean,
        ..LevelMeta::default()
    });
    let cells = pack_cells(&world, &bake(&world, &BakeConfig::default()));
    let cam = Camera { cell: patch.at(2, 17), pos: [0.5, 0.5, 3.0], yaw: 0.0, pitch: -0.12, ..Camera::default() };
    let (glow_on, glow_off, n) =
        far_glow(&ctx, &world, &cells, cam, |s| s.surf == 12 && s.pos[0] > 0.99 && s.pos[2] < 2.9);
    eprintln!("low sky past the edge: {n} pixels, sun glow without shafts {glow_off:.4}, with {glow_on:.4}");
    assert!(n >= 200, "the view must hold sky below the horizon past the edge: {n}");
    assert!(glow_off > 0.0, "without shafts the low sky's fog glows: {glow_off}");
    // About a tenth of the fog lies past the edge, in the sun.
    assert!(glow_on < 0.45 * glow_off, "with shafts the low sky keeps {glow_on} of a glow of {glow_off}");
    assert!(glow_on > 0.02 * glow_off, "the fog past the world's edge keeps its glow: {glow_on} of {glow_off}");
}

// Review of #120: the quarter-resolution shafts are upsampled by distance, so the top of a shaded
// wall seen against the sky takes no lit glow from the sky texels next to it.
#[test]
fn shaded_silhouettes_take_no_glow_from_the_sky() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = physical_context_or_skip("shaded_silhouettes_take_no_glow_from_the_sky") else { return };
    let world = walled_courtyard();
    // In the east wall's shade, looking up at its top against the sky.
    let cam = Camera { pitch: 0.75, ..shaded_camera() };
    let render = |shafts: bool, phase_g: f32| -> (Vec<[f32; 4]>, Renderer) {
        let mut r = renderer(&ctx, &world, config(RayQuality::High, shafts));
        let px = shoot(&ctx, &mut r, &world, cam, hazy_sky(phase_g));
        (px, r)
    };
    let (on, r) = render(true, 0.7);
    let g = r.read_gbuffer(&ctx.device, &ctx.queue).expect("a frame was drawn");
    let (off, _) = render(false, 0.7);
    let (none, _) = render(false, 0.0);
    // Wall pixels with sky within 6 pixels above them.
    let edge: Vec<usize> = (0..SIZE * SIZE)
        .filter(|&i| {
            let (x, y) = (i % SIZE, i / SIZE);
            g.samples[i as usize].surf == 4 && (1..=6).any(|d| y >= d && g.at(x, y - d).surf == 12)
        })
        .map(|i| i as usize)
        .collect();
    let glow = |px: &[[f32; 4]]| edge.iter().map(|&i| luminance(px[i]) - luminance(none[i])).sum::<f32>();
    let (glow_on, glow_off) = (glow(&on), glow(&off));
    eprintln!("skyline: {} wall pixels, sun glow without shafts {glow_off:.4}, with {glow_on:.4}", edge.len());
    assert!(edge.len() >= 20, "the view must hold the wall's top against the sky: {}", edge.len());
    assert!(glow_off > 0.0);
    // Measured 2.4 % with the distance weights, 16.7 % with a plain tent over the same texels.
    assert!(glow_on < 0.08 * glow_off, "the shaded wall top keeps {glow_on} of a glow of {glow_off}");
}

/// Cost of the pass among 30 alpha-card trees (the forest case of the report), 1280 x 720,
/// physical, ray quality `High` and `Ultra`, looking through the trees towards a sun 20 degrees
/// up: median GPU time of the `probe` span (probes plus fog shafts) and of the whole traced frame,
/// shafts on and off. With `MANIFOLD_SHAFTS_OUT=<dir>` it also writes the pictures there as PNG.
/// Run: `cargo test -p manifold-render --test issues_gpu issue_120_fog_shafts::fog_shafts_cost_under_trees --
/// --ignored --nocapture`.
#[test]
#[ignore = "timing: run by hand on a GPU"]
fn fog_shafts_cost_under_trees() {
    let _gpu = crate::gpu_lock();
    use manifold_core::gpu::LightBake;
    use manifold_render::{MsStats, PassId};
    let Some(ctx) = physical_context_or_skip("fog_shafts_cost_under_trees") else { return };
    if !ctx.device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
        eprintln!("skipping fog_shafts_cost_under_trees: adapter lacks TIMESTAMP_QUERY");
        return;
    }
    let (world, _patch, reg, placements, cam) = foliage_scene::thirty_tree_yard();
    let frame = reg.build_gpu_frame(&world, &placements);
    let cells = pack_cells(&world, &LightBake::flat(world.len(), 0.5));
    let mut sky = SkySettings { model: SkyModel::Physical, sun_dir: dir_from_el_az(20.0, 0.0), ..world.meta.sky };
    sky.height_fog.phase_g = 0.7;
    let (w, h) = (1280u32, 720u32);
    for (quality, shafts) in [
        (RayQuality::High, false),
        (RayQuality::High, true),
        (RayQuality::Ultra, false),
        (RayQuality::Ultra, true),
    ] {
        let cfg = RenderConfig {
            output_size: (w, h),
            upscale_mode: UpscaleMode::Bilinear,
            quality_preset: QualityPreset::NativeAA,
            shading: ShadingModel::Physical,
            quality,
            fog_shafts: shafts,
            ..RenderConfig::default()
        };
        let mut r = renderer_for(&ctx, cfg);
        r.upload_cells(&ctx.device, &ctx.queue, &cells);
        r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);
        r.set_gpu_timing(true);
        let scene = |reset| FrameScene {
            world: Some(&world),
            camera: cam,
            meshes: Some(&frame),
            sky,
            fog_density: 0.05,
            post: manual_exposure(14.5),
            reset_history: reset,
            ..FrameScene::default()
        };
        let (mut probe, mut traced, mut last) = (Vec::new(), Vec::new(), None);
        let mut rgba = Vec::new();
        for i in 0..72 {
            rgba = render_frames(&ctx, &mut r, 1, |_| scene(i == 0));
            if let Some(p) = r.gpu_pass_ms()
                && i >= 12
                && last != Some(p.frame)
            {
                last = Some(p.frame);
                probe.extend(p.passes.iter().filter(|(id, _)| *id == PassId::Probe).map(|(_, ms)| *ms));
                traced.push(p.traced_ms);
            }
        }
        assert_eq!(r.fog_shafts_ran(), shafts);
        let (p, t) = (MsStats::of(&probe), MsStats::of(&traced));
        eprintln!(
            "{quality:?} fog shafts {}: probe span median {:.3} ms (p90 {:.3}), traced frame median {:.3} ms (p90 {:.3}), {} frames",
            if shafts { "on " } else { "off" },
            p.median,
            p.p90,
            t.median,
            t.p90,
            t.count
        );
        if let Ok(dir) = std::env::var("MANIFOLD_SHAFTS_OUT") {
            let name = format!("fog_shafts_{quality:?}_{}.png", if shafts { "on" } else { "off" });
            let path = std::path::Path::new(&dir).join(name);
            let file = std::fs::File::create(&path).expect("create png");
            let mut enc = png::Encoder::new(std::io::BufWriter::new(file), w, h);
            enc.set_color(png::ColorType::Rgba);
            enc.set_depth(png::BitDepth::Eight);
            enc.write_header().and_then(|mut wr| wr.write_image_data(&rgba)).expect("write png");
            eprintln!("wrote {}", path.display());
        }
    }
}

/// Cost of the pass when much of the view is far misses (the falling valley at 1280 x 720, a low
/// sun ahead and to the left): median GPU time of the `probe` span (probes plus fog shafts) and
/// of the whole traced frame, shafts on and off. Run: `cargo test -p manifold-render --test
/// issues_gpu issue_120_fog_shafts::fog_shafts_cost_far_misses -- --ignored --nocapture`.
#[test]
#[ignore = "timing: run by hand on a GPU"]
fn fog_shafts_cost_far_misses() {
    let _gpu = crate::gpu_lock();
    use manifold_core::gpu::LightBake;
    use manifold_render::{MsStats, PassId};
    let Some(ctx) = physical_context_or_skip("fog_shafts_cost_far_misses") else { return };
    if !ctx.device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
        eprintln!("skipping fog_shafts_cost_far_misses: adapter lacks TIMESTAMP_QUERY");
        return;
    }
    let (world, cam) = falling_valley();
    let cells = pack_cells(&world, &LightBake::flat(world.len(), 0.5));
    let cam = Camera { pitch: -0.1, ..cam };
    for (quality, shafts) in [
        (RayQuality::High, false),
        (RayQuality::High, true),
        (RayQuality::Ultra, false),
        (RayQuality::Ultra, true),
    ] {
        let cfg = RenderConfig { output_size: (1280, 720), ..config(quality, shafts) };
        let mut r = renderer_for(&ctx, cfg);
        r.upload_cells(&ctx.device, &ctx.queue, &cells);
        r.set_gpu_timing(true);
        let (mut probe, mut traced, mut last) = (Vec::new(), Vec::new(), None);
        for i in 0..72 {
            let _ = render_frames(&ctx, &mut r, 1, |_| FrameScene {
                world: Some(&world),
                camera: cam,
                sky: north_east_sky(0.7),
                fog_density: 0.03,
                post: manual_exposure(13.0),
                reset_history: i == 0,
                ..FrameScene::default()
            });
            if let Some(p) = r.gpu_pass_ms()
                && i >= 12
                && last != Some(p.frame)
            {
                last = Some(p.frame);
                probe.extend(p.passes.iter().filter(|(id, _)| *id == PassId::Probe).map(|(_, ms)| *ms));
                traced.push(p.traced_ms);
            }
        }
        assert_eq!(r.fog_shafts_ran(), shafts);
        let (p, t) = (MsStats::of(&probe), MsStats::of(&traced));
        eprintln!(
            "far misses, {quality:?} fog shafts {}: probe span median {:.3} ms, traced frame median {:.3} ms, {} frames",
            if shafts { "on " } else { "off" },
            p.median,
            t.median,
            t.count
        );
    }
}

/// The pipeline compiles the physical light shader a second time. It is built with the other
/// physical pipelines when the settings will use it (so the first frame with fog does not hitch),
/// stays unbuilt while they cannot, and the frames come out the same either way.
#[test]
fn fog_shafts_pipeline_is_built_ahead_of_the_first_frame_that_uses_it() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = physical_context_or_skip("fog_shafts_pipeline_is_built_ahead") else { return };
    let world = walled_courtyard();

    // Built by `prepare_physical` for High and Ultra with `fog_shafts` on ...
    for quality in [RayQuality::High, RayQuality::Ultra] {
        let r = renderer(&ctx, &world, config(quality, true));
        assert!(r.fog_shafts_pipeline_ready(), "{quality:?}: not built before the first frame");
    }
    // ... and not when the settings never use it: `fog_shafts` off, Low quality, a debug view,
    // or stylised shading (no physical pipelines at all, so no extra compile time there).
    assert!(!renderer(&ctx, &world, config(RayQuality::High, false)).fog_shafts_pipeline_ready());
    assert!(!renderer(&ctx, &world, config(RayQuality::Low, true)).fog_shafts_pipeline_ready());
    let debug = RenderConfig { debug_view: manifold_render::DebugView::Depth, ..config(RayQuality::High, true) };
    assert!(!renderer(&ctx, &world, debug).fog_shafts_pipeline_ready());
    let stylised = RenderConfig { shading: ShadingModel::Stylised, ..config(RayQuality::High, true) };
    assert!(!renderer(&ctx, &world, stylised).fog_shafts_pipeline_ready());

    // Same frames with the pipeline built ahead and built lazily by the first frame that wants it
    // (a renderer prepared at Low quality, then raised to High).
    let frames = |r: &mut Renderer| {
        render_frames(&ctx, r, 4, |reset| FrameScene {
            camera: shaded_camera(),
            world: Some(&world),
            sky: hazy_sky(0.7),
            fog_density: FOG_DENSITY,
            post: manual_exposure(13.0),
            reset_history: reset,
            ..FrameScene::default()
        })
    };
    let mut early = renderer(&ctx, &world, config(RayQuality::High, true));
    assert!(early.fog_shafts_pipeline_ready());
    let early_bytes = frames(&mut early);
    assert!(early.fog_shafts_ran(), "the pass runs in a fogged frame");

    let mut lazy = renderer(&ctx, &world, config(RayQuality::Low, true));
    assert!(!lazy.fog_shafts_pipeline_ready());
    lazy.config.quality = RayQuality::High;
    let lazy_bytes = frames(&mut lazy);
    assert!(lazy.fog_shafts_ran() && lazy.fog_shafts_pipeline_ready(), "the first wanting frame builds it");
    assert_eq!(early_bytes, lazy_bytes, "building the pipeline ahead must not change a frame");
}
