//! Issue #156 (review follow-up): a translucent sheet reflects `1 - t` of the light on its near
//! side and passes on the share `t` of the light on its far side on every path that lights it in
//! physical shading, not only the sun's (`issue_156_sheet_energy.rs`). Each test lights a
//! horizontal sheet (linear base 0.9, roughness 0.9, unless said otherwise) at height `SHEET_Z`
//! in a dark room (albedo 0.01) through one path only and checks
//!
//! - the lit side at translucency `t` against the same sheet at `t = 0`, times `1 - t`;
//! - the far side against the lit side's incident light times `t`: a diffuse sheet's far side
//!   sends out `t * base * E / pi`, and its lit side at `t = 0` about `kd * base * E / pi`
//!   (`kd` = 1 - the mean Fresnel of a dielectric = 0.914), so `far(t) / (t * lit(0))` is about
//!   `1 / kd` = 1.09, a little less for the lit side's small specular share;
//! - against the CPU reference integrator where it has the path (local lamps).
//!
//! Each assertion fails if the `1 - t` scaling or the far-side term of its path is removed; the
//! comment on each test names the shader line it protects.
//!
//! Set `MANIFOLD_156_OUT=<dir>` to also write the rendered PNGs.

use manifold_assets::math::linear_to_srgb;
use manifold_assets::starter::MeshPlacement;
use manifold_assets::{
    AssetRegistry, AtlasImage, CoordSpace, MaterialOverride, MeshAsset, MeshImportOptions, MeshMaterial, MeshNode,
    PartBuilder,
};
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{GeometryMode, LevelMeta, Light, Pose, SkySettings};
use manifold_light::{BakeConfig, bake};
use manifold_render::reference::{
    EngineUnits, RefCamera, RefConfig, RefCrop, RefEnvironment, RefPose, ref_scene_from_pose, render_reference,
};
use manifold_render::test_support::{
    manual_exposure, physical_context_or_skip, read_resolved_linear, render_frames, renderer_for,
};
use manifold_render::{
    DebugView, DynamicLightInput, FlashlightState, FrameScene, GpuContext, QualityPreset, RayQuality, RenderConfig,
    ShadingModel, UpscaleMode, ev100_to_exposure,
};

const W: u32 = 128;
const H: u32 = 72;
const MAT_DARK: u8 = 200;
const SHEET_Z: f32 = 0.6;
const T: f32 = 0.6;
const EV100: f32 = 8.0;
const SUN_EV100: f32 = 14.0;

#[derive(Clone, Copy, PartialEq)]
enum Mirror {
    None,
    /// A vertical mirror at `x = 0.95` facing `-x` (the sheet then ends at `x = 0.85`).
    Wall,
    /// A horizontal mirror on the floor under the sheet.
    Floor,
}

#[derive(Clone, Copy)]
struct Shot {
    t: f32,
    /// Linear base colour of the sheet.
    base: f32,
    rough: f32,
    /// Sun direction (black sky); `None` puts the sun below the horizon.
    sun: Option<[f32; 3]>,
    /// A grey sky (and no sun).
    sky_grey: bool,
    probes: bool,
    /// One dynamic light: position (cell space) and whether it casts shadows.
    lamp: Option<([f32; 3], bool)>,
    flashlight: bool,
    /// A closed room with a lit ceiling panel over the sheet (and no sky).
    luminaire: bool,
    quality: RayQuality,
    mirror: Mirror,
    /// Camera position, yaw and pitch.
    cam: ([f32; 3], f32, f32),
    frames: u32,
    /// Manual exposure (EV100). Sunlit shots use `SUN_EV100`: a reflection that is not a perfect
    /// mirror is clamped against fireflies at a fixed level of the exposed picture, which must lie
    /// far above the sheet's radiance.
    ev: f32,
}

const ABOVE: ([f32; 3], f32, f32) = ([0.5, 0.5, SHEET_Z + 0.5], 0.0, -1.5);
const BELOW: ([f32; 3], f32, f32) = ([0.5, 0.5, SHEET_Z - 0.3], 0.0, 1.5);

impl Shot {
    fn new(t: f32) -> Self {
        Self {
            t,
            base: 0.9,
            rough: 0.9,
            sun: None,
            sky_grey: false,
            probes: false,
            lamp: None,
            flashlight: false,
            luminaire: false,
            quality: RayQuality::High,
            mirror: Mirror::None,
            cam: ABOVE,
            frames: 8,
            ev: EV100,
        }
    }
    fn at(self, t: f32) -> Self {
        Self { t, ..self }
    }
    fn from(self, cam: ([f32; 3], f32, f32)) -> Self {
        Self { cam, ..self }
    }
}

struct Built {
    world: manifold_core::world::World,
    cells: Vec<manifold_core::gpu::GpuCell>,
    cell: u32,
    sky: SkySettings,
    reg: AssetRegistry,
    lights: Vec<DynamicLightInput>,
}

fn dark_override() -> MaterialOverride {
    let v = (linear_to_srgb(0.01) * 255.0).round() as u8;
    let mut ov = MaterialOverride::new(AtlasImage { width: 4, height: 4, rgba: [v, v, v, 255].repeat(16) });
    ov.orm = Some(AtlasImage { width: 4, height: 4, rgba: [255, 255, 0, 255].repeat(16) });
    ov
}

fn build(s: &Shot) -> Built {
    let mut wb = WorldBuilder::new();
    let (ceil_z, ceil_mat) = if s.luminaire { (1.5, MAT_DARK) } else { (3.0, mat::SKY) };
    let room = wb.euclidean_room(3, 3, 0.0, ceil_z, MAT_DARK, MAT_DARK, ceil_mat, false, 0);
    let cell = room.at(1, 1);
    if s.luminaire {
        wb.cell_mut(cell).light = Light::On;
    } else {
        wb.open_boundary(&room);
    }
    let grey = if s.sky_grey { [0.6; 3] } else { [0.0; 3] };
    let sky = SkySettings {
        enabled: !s.luminaire,
        zenith_color: grey,
        horizon_color: grey,
        sun_intensity: 0.0,
        sun_dir: s.sun.unwrap_or([0.95, 0.0, -0.3]),
        sun_color: [1.0, 1.0, 1.0],
        sun_illuminance_lux: 100_000.0,
        ..SkySettings::default()
    };
    let world = wb.finish(LevelMeta {
        name: "issue156_sheet_paths".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky,
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let cells = if s.luminaire {
        pack_cells(&world, &bake(&world, &BakeConfig::default()))
    } else {
        pack_cells(&world, &LightBake::flat(world.len(), 0.0))
    };

    let c = linear_to_srgb(s.base);
    let (lo, hi) = (0.05f32, 0.95f32);
    let sheet_hi_x = if s.mirror == Mirror::Wall { 0.85 } else { hi };
    let mut pb = PartBuilder::new(0);
    pb.add_quad(
        [
            [lo, lo, SHEET_Z],
            [sheet_hi_x, lo, SHEET_Z],
            [sheet_hi_x, hi, SHEET_Z],
            [lo, hi, SHEET_Z],
        ],
        [0.0, 0.0, 1.0],
        [c, c, c, 1.0],
        s.rough,
        0.0,
    );
    let mut sheet = pb.finish();
    sheet.surface.material = 1;
    let mut parts = vec![sheet];
    if s.mirror != Mirror::None {
        // A white metal mirror (per-triangle values: no material).
        let mut mb = PartBuilder::new(0);
        mb.set_metallic(1.0);
        if s.mirror == Mirror::Wall {
            mb.add_quad(
                [[0.95, hi, 0.0], [0.95, lo, 0.0], [0.95, lo, 1.4], [0.95, hi, 1.4]],
                [-1.0, 0.0, 0.0],
                [1.0; 4],
                0.0,
                0.0,
            );
        } else {
            mb.add_quad(
                [[lo, lo, 0.02], [hi, lo, 0.02], [hi, hi, 0.02], [lo, hi, 0.02]],
                [0.0, 0.0, 1.0],
                [1.0; 4],
                0.0,
                0.0,
            );
        }
        parts.push(mb.finish());
    }
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    let material =
        MeshMaterial { name: "sheet".into(), double_sided: true, translucency: s.t, ..MeshMaterial::default() }
            .with_surface(s.rough, 0.0);
    let mesh = MeshAsset::finish_full_with_options(
        "sheet",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        parts,
        Vec::new(),
        Vec::new(),
        MeshImportOptions::scale(1.0).keep_origin(),
    )
    .with_materials(vec![material]);
    let mut reg = AssetRegistry::empty();
    reg.set_material_override(MAT_DARK, dark_override()).expect("dark");
    reg.add_mesh(mesh, false).expect("sheet");
    let lights = s
        .lamp
        .map(|(pos, casts_shadow)| DynamicLightInput {
            cell,
            pos,
            color: [1.0, 1.0, 1.0],
            intensity: 4.0,
            radius: 6.0,
            casts_shadow,
            ..DynamicLightInput::default()
        })
        .into_iter()
        .collect();
    Built { world, cells, cell, sky, reg, lights }
}

fn camera(cell: u32, cam: ([f32; 3], f32, f32)) -> Camera {
    Camera { cell, pos: cam.0, yaw: cam.1, pitch: cam.2, ..Camera::default() }
}

fn placement(cell: u32) -> [MeshPlacement<'static>; 1] {
    [MeshPlacement { mesh_id: "sheet", pose: Pose::new(cell, 0.0, 0.0, 0.0), ..Default::default() }]
}

fn lum(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

/// Mean linear luminance (cd/m2) of the middle of the GPU picture.
fn gpu(ctx: &GpuContext, s: Shot) -> f32 {
    let b = build(&s);
    let frame = b.reg.build_gpu_frame(&b.world, &placement(b.cell));
    let cfg = RenderConfig {
        quality: s.quality,
        upscale_mode: UpscaleMode::Bilinear,
        quality_preset: QualityPreset::NativeAA,
        output_size: (W, H),
        debug_view: DebugView::None,
        shading: ShadingModel::Physical,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(ctx, cfg);
    r.set_probe_updates(s.probes);
    r.upload_cells(&ctx.device, &ctx.queue, &b.cells);
    r.upload_material_overrides(&ctx.device, &ctx.queue, &b.reg);
    r.upload_mesh_assets(&ctx.device, &ctx.queue, &b.reg);
    let flashlight = if s.flashlight {
        FlashlightState { enabled: true, ..FlashlightState::default() }
    } else {
        FlashlightState::default()
    };
    let img = render_frames(ctx, &mut r, s.frames, |reset| FrameScene {
        world: Some(&b.world),
        camera: camera(b.cell, s.cam),
        meshes: Some(&frame),
        dynamic_lights: &b.lights,
        flashlight,
        sky: b.sky,
        fog_density: 0.0,
        post: manual_exposure(s.ev),
        reset_history: reset,
        ..FrameScene::default()
    });
    if let Ok(dir) = std::env::var("MANIFOLD_156_OUT") {
        let name = format!(
            "{dir}/shot_{:.0}_{:.0}_{:.0}_{}.png",
            s.cam.0[0] * 100.0,
            s.cam.0[2] * 100.0,
            s.t * 10.0,
            s.frames
        );
        let f = std::fs::File::create(name).expect("png");
        let mut e = png::Encoder::new(std::io::BufWriter::new(f), W, H);
        e.set_color(png::ColorType::Rgba);
        e.write_header().expect("hdr").write_image_data(&img).expect("png");
    }
    let lin = read_resolved_linear(ctx, &r);
    let (rw, rh) = r.render_size();
    let p_exp = ev100_to_exposure(s.ev);
    let mut sum = 0.0f64;
    let mut n = 0usize;
    for y in (rh / 2 - 6)..(rh / 2 + 6) {
        for x in (rw / 2 - 6)..(rw / 2 + 6) {
            let c = lin[(y * rw + x) as usize];
            sum += f64::from(lum([c[0], c[1], c[2]])) / f64::from(p_exp);
            n += 1;
        }
    }
    (sum / n as f64) as f32
}

/// Mean linear luminance (cd/m2) of the middle of the reference integrator's picture (direct
/// light only).
fn reference(s: Shot) -> f32 {
    let b = build(&s);
    let frame = b.reg.build_gpu_frame(&b.world, &placement(b.cell));
    let cam = camera(b.cell, s.cam);
    let pose = RefPose {
        world: &b.world,
        cells: &b.cells,
        meshes: Some(&frame),
        registry: &b.reg,
        camera: cam,
        sky: b.sky,
        dynamic_lights: &b.lights,
        light_color: [1.0; 3],
        time_secs: 0.0,
    };
    let tr = ref_scene_from_pose(&pose, RefEnvironment::Black, &EngineUnits::default()).expect("translate");
    let (w, h) = (48u32, 27u32);
    let img = render_reference(
        &tr.scene,
        &RefCamera::new(cam, w, h),
        RefCrop::full(w, h),
        &RefConfig { spp: 16, max_bounces: 0, threads: 2, ..RefConfig::default() },
    )
    .expect("render");
    let mut sum = 0.0f64;
    let mut n = 0usize;
    for y in (h / 2 - 4)..(h / 2 + 4) {
        for x in (w / 2 - 4)..(w / 2 + 4) {
            sum += f64::from(lum(img.radiance[(y * w + x) as usize]));
            n += 1;
        }
    }
    (sum / n as f64) as f32
}

/// The lit side at `T` over the lit side at 0 (want `1 - T`) and the far side at `T` over `T`
/// times the lit side at 0 (want about `1 / kd`), for the light reaching the sheet's top.
/// `lit` lights the top and is seen from above; `far` lights the top and is seen from below.
fn check_sides(what: &str, lit_t: f32, lit_0: f32, far_t: Option<f32>, lit_tol: f32, far_range: (f32, f32)) {
    assert!(lit_0 > 0.01, "{what}: the sheet is lit ({lit_0} cd/m2)");
    let lit_ratio = lit_t / lit_0;
    println!("#156 {what}: lit side at t = {T} over t = 0: {lit_ratio:.4} (want {:.2})", 1.0 - T);
    assert!(
        (lit_ratio - (1.0 - T)).abs() <= lit_tol,
        "{what}: the lit side at translucency {T} is {lit_ratio:.4} of the opaque sheet's, want {:.2}",
        1.0 - T
    );
    if let Some(far_t) = far_t {
        let far_ratio = far_t / (T * lit_0);
        println!("#156 {what}: far side over t x lit side at t = 0: {far_ratio:.4}");
        assert!(
            (far_range.0..=far_range.1).contains(&far_ratio),
            "{what}: the far side sends out {far_ratio:.4} x t x the opaque lit side, want {far_range:?}"
        );
    }
}

/// Lamp above the sheet (lights its top) and its mirror image below the sheet (lights the top's
/// far side): the same irradiance on the sheet, so the camera above sees the lit side in the
/// first case and the far side in the second.
const LAMP_ABOVE: [f32; 3] = [0.3, 0.35, SHEET_Z + 0.3];
const LAMP_BELOW: [f32; 3] = [0.3, 0.35, SHEET_Z - 0.3];

fn lamp_case(ctx: &GpuContext, what: &str, casts_shadow: bool, quality: RayQuality) {
    let lit = Shot { lamp: Some((LAMP_ABOVE, casts_shadow)), quality, ..Shot::new(T) };
    let far = Shot { lamp: Some((LAMP_BELOW, casts_shadow)), quality, ..Shot::new(T) };
    let lit_t = gpu(ctx, lit);
    let lit_0 = gpu(ctx, lit.at(0.0));
    let far_t = gpu(ctx, far);
    let ref_lit = reference(lit);
    let ref_far = reference(far);
    println!(
        "#156 {what}: GPU lit {lit_t:.1} (t = 0: {lit_0:.1}), far {far_t:.1}; reference lit {ref_lit:.1}, far {ref_far:.1} cd/m2"
    );
    check_sides(what, lit_t, lit_0, Some(far_t), 0.03, (1.03, 1.14));
    for (side, g, r) in [("lit", lit_t, ref_lit), ("far", far_t, ref_far)] {
        assert!((g / r - 1.0).abs() < 0.08, "{what}, {side} side: GPU {g:.1} against reference {r:.1} cd/m2");
    }
}

/// Sampled local light (a shadow-casting lamp, `JOB_LIGHT0/1`). Protects, in `light_phys_jobs.wgsl`,
/// the near-side weight `(1.0 - l_trans) / max(1.0 - p_far, ..)` in `phys_start_job` and the
/// far-side `pp_add_through(pp, scrub_nonfinite_pos(w * (ndl / PI)))` in `end_job`.
#[test]
fn a_sheet_lit_by_a_sampled_lamp_keeps_its_energy() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = physical_context_or_skip("a_sheet_lit_by_a_sampled_lamp_keeps_its_energy") else { return };
    lamp_case(&ctx, "sampled lamp", true, RayQuality::High);
}

/// Unshadowed dynamic light (`phys_dynamic_lights`). Protects, in `light_phys_lights.wgsl`,
/// `let irr_front = irr_f * (1.0 - trans);` and `*through = *through + ..`, and in
/// `light_phys_jobs.wgsl` `pp_add_through(&pp, dyn_through)`.
#[test]
fn a_sheet_lit_by_an_unshadowed_lamp_keeps_its_energy() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = physical_context_or_skip("a_sheet_lit_by_an_unshadowed_lamp_keeps_its_energy") else { return };
    lamp_case(&ctx, "unshadowed lamp", false, RayQuality::High);
}

/// A lit ceiling panel (luminaire) over the sheet. At `RayQuality::High` it is sampled by the
/// light jobs (the lines of the sampled-lamp test, through the luminaire RIS); at
/// `RayQuality::Off` it goes through the unshadowed luminaire loop of `phys_begin_pixel`, whose
/// `luminaire_point_irradiance(..) * (1.0 - near_trans)` and
/// `pp_add_through(&pp, e * (near_trans * -ndl_raw / PI))` this protects.
#[test]
fn a_sheet_lit_by_a_luminaire_keeps_its_energy() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = physical_context_or_skip("a_sheet_lit_by_a_luminaire_keeps_its_energy") else { return };
    for (quality, what) in [
        (RayQuality::High, "luminaire, sampled"),
        (RayQuality::Off, "luminaire, ray quality off"),
    ] {
        let s = Shot { luminaire: true, quality, ..Shot::new(T) };
        let lit_t = gpu(&ctx, s);
        let lit_0 = gpu(&ctx, s.at(0.0));
        let far_t = gpu(&ctx, s.from(BELOW));
        println!("#156 {what}: lit {lit_t:.1} (t = 0: {lit_0:.1}), far {far_t:.1} cd/m2");
        check_sides(what, lit_t, lit_0, Some(far_t), 0.03, (1.03, 1.14));
    }
}

/// The camera's flashlight, which lights the side the camera sees. Protects, in
/// `light_phys_lights.wgsl`, the flashlight's `* (1.0 - trans)`.
#[test]
fn a_sheet_lit_by_the_flashlight_keeps_its_energy() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = physical_context_or_skip("a_sheet_lit_by_the_flashlight_keeps_its_energy") else { return };
    let s = Shot { flashlight: true, ..Shot::new(T) };
    let lit_t = gpu(&ctx, s);
    let lit_0 = gpu(&ctx, s.at(0.0));
    println!("#156 flashlight: lit {lit_t:.2} (t = 0: {lit_0:.2}) cd/m2");
    check_sides("flashlight", lit_t, lit_0, None, 0.03, (0.0, 0.0));
}

/// Sky light through the probes (no sun, a grey sky, probes on), on a matte sheet: protects, in
/// `phys_finish_pixel`, `indirect = indirect * (occlusion * front_scale)` (probe and bounce
/// diffuse) and the far side's `pp_add_through(pp, back_irr * (sheet_trans / PI))`. On a black
/// glossy sheet, which sends out only its reflection: at `High` (traced reflection rays) the
/// reflection ray's `rad * slot.throughput * front_scale`, at `Low` the probe specular's
/// `dfg * probe_rad * (spec_occ * front_scale)`.
#[test]
fn a_sheet_lit_by_sky_and_probe_light_keeps_its_energy() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = physical_context_or_skip("a_sheet_lit_by_sky_and_probe_light_keeps_its_energy") else { return };
    // The grey sky gives the sheet about 1 cd/m2: a low exposure keeps it well inside half floats.
    let s = Shot { sky_grey: true, probes: true, frames: 48, ev: 2.0, ..Shot::new(T) };
    let lit_t = gpu(&ctx, s);
    let lit_0 = gpu(&ctx, s.at(0.0));
    let far_t = gpu(&ctx, s.from(BELOW));
    println!("#156 sky and probes: lit {lit_t:.1} (t = 0: {lit_0:.1}), far {far_t:.1} cd/m2");
    // Looser on the lit side: the cell's probes under the sheet also see the sheet's own glowing
    // far side, and some of it comes back through the sheet (the probes' coarse grid, see AGENTS.md).
    check_sides("sky and probes", lit_t, lit_0, Some(far_t), 0.1, (0.95, 1.25));

    for (quality, what) in [(RayQuality::High, "reflection ray"), (RayQuality::Low, "probe specular")] {
        let g = Shot { base: 0.0, rough: 0.1, quality, ..s };
        let lit_t = gpu(&ctx, g);
        let lit_0 = gpu(&ctx, g.at(0.0));
        println!("#156 {what} (black glossy sheet): lit {lit_t:.2} (t = 0: {lit_0:.2}) cd/m2");
        check_sides(what, lit_t, lit_0, None, 0.03, (0.0, 0.0));
    }
}

/// Secondary hits (`shade_secondary`), seen in a mirror and compared with the sheet seen directly.
/// A vertical mirror shows the sunlit top: protects `rho * (irr * ((1.0 - surf.translucency) / PI))`.
/// A mirror under the sheet shows its far side: protects
/// `rad + surf.base * (irr_back * (surf.translucency / PI))` (and the far-side sun ray of
/// `phys_start_slot_sun`).
#[test]
fn a_translucent_sheet_seen_in_a_mirror_keeps_its_energy() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = physical_context_or_skip("a_translucent_sheet_seen_in_a_mirror_keeps_its_energy") else {
        return;
    };
    let h = 60.0f32.to_radians();
    // Lit top in the wall mirror: the sun from -x, so the mirror at +x does not shade the sheet.
    let wall = Shot {
        sun: Some([-h.cos(), 0.0, h.sin()]),
        mirror: Mirror::Wall,
        cam: ([0.45, 0.5, 1.5], 0.0, -0.75),
        ev: SUN_EV100,
        ..Shot::new(T)
    };
    let sec_t = gpu(&ctx, wall);
    let sec_0 = gpu(&ctx, wall.at(0.0));
    let direct_t = gpu(&ctx, wall.from(ABOVE));
    let direct_0 = gpu(&ctx, wall.at(0.0).from(ABOVE));
    println!(
        "#156 mirror, lit side: in the mirror {sec_t:.0} (t = 0: {sec_0:.0}), seen directly {direct_t:.0} (t = 0: {direct_0:.0}) cd/m2"
    );
    check_sides("mirror, lit side", sec_t, sec_0, None, 0.03, (0.0, 0.0));
    for (g, d) in [(sec_t, direct_t), (sec_0, direct_0)] {
        assert!((g / d - 1.0).abs() < 0.15, "mirror, lit side: {g:.0} in the mirror against {d:.0} cd/m2 directly");
    }

    // Far side in the floor mirror under the sheet, the sun above.
    let floor = Shot {
        sun: Some([-h.cos(), 0.0, h.sin()]),
        mirror: Mirror::Floor,
        cam: ([0.3, 0.5, SHEET_Z - 0.25], 0.0, -1.2),
        ev: SUN_EV100,
        ..Shot::new(T)
    };
    let sec_far = gpu(&ctx, floor);
    let sec_far_0 = gpu(&ctx, floor.at(0.0));
    let direct_far = gpu(&ctx, floor.from(BELOW));
    println!(
        "#156 mirror, far side: in the mirror {sec_far:.0} (t = 0: {sec_far_0:.0}), seen directly {direct_far:.0} cd/m2"
    );
    assert!(direct_far > 1000.0, "the sun comes through the sheet ({direct_far})");
    assert!(
        (sec_far / direct_far - 1.0).abs() < 0.15,
        "mirror, far side: {sec_far:.0} in the mirror against {direct_far:.0} cd/m2 directly"
    );
    assert!(sec_far_0 < 0.05 * sec_far, "an opaque sheet's far side is dark in the mirror ({sec_far_0})");
}
