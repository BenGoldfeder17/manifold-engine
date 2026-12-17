//! Six small scenes built in code for regression hashing and GPU tests (no files, no stock content).

use crate::{
    DebugView, DynamicLightInput, FlashlightState, FrameScene, GpuContext, QualityPreset, RayQuality, RenderConfig,
    Renderer, ShadingModel, UpscaleMode, test_support,
};
use manifold_assets::starter::MeshPlacement;
use manifold_assets::{
    AssetRegistry, AtlasImage, CoordSpace, GAME_MATERIAL_FIRST, MESH_TEX_SIZE, MaterialOverride, MeshAsset,
    MeshGpuFrame, MeshNode, MeshTilt, PartBuilder,
};
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::{EYE, decal, decor, mat};
use manifold_core::gpu::{GpuCell, pack_cells};
use manifold_core::view::{Camera, DecalSurface, PlacedDecal, PostEffectsState, SpriteInst};
use manifold_core::world::{EdgeKind, GeometryMode, LevelMeta, Light, Pose, SkySettings, World};
use manifold_light::{BakeConfig, bake};
use std::ops::Range;

/// Cell-id range of room B in [`FixtureId::Portals`] (`grid(3, 3)` built second).
pub const PORTALS_ROOM_B: Range<u32> = 9..18;
/// Cell-id range of room C in [`FixtureId::Portals`] (`grid(3, 3)` built third).
pub const PORTALS_ROOM_C: Range<u32> = 18..27;

/// Output size of every [`LookCase`].
pub const LOOK_SIZE: (u32, u32) = (256, 144);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FixtureId {
    RoomLights,
    CourtyardSun,
    Portals,
    Meshes,
    Materials,
    Dynamic,
}

pub const ALL_FIXTURES: [FixtureId; 6] = [
    FixtureId::RoomLights,
    FixtureId::CourtyardSun,
    FixtureId::Portals,
    FixtureId::Meshes,
    FixtureId::Materials,
    FixtureId::Dynamic,
];

impl FixtureId {
    /// `room_lights`, `courtyard_sun`, `portals`, `meshes`, `materials`, `dynamic`.
    pub fn name(self) -> &'static str {
        match self {
            Self::RoomLights => "room_lights",
            Self::CourtyardSun => "courtyard_sun",
            Self::Portals => "portals",
            Self::Meshes => "meshes",
            Self::Materials => "materials",
            Self::Dynamic => "dynamic",
        }
    }

    /// Inverse of [`FixtureId::name`] (exact, lower case); `None` for anything else.
    pub fn from_name(s: &str) -> Option<Self> {
        match s {
            "room_lights" => Some(Self::RoomLights),
            "courtyard_sun" => Some(Self::CourtyardSun),
            "portals" => Some(Self::Portals),
            "meshes" => Some(Self::Meshes),
            "materials" => Some(Self::Materials),
            "dynamic" => Some(Self::Dynamic),
            _ => None,
        }
    }
}

/// Everything one fixture frame needs. Built deterministically: two [`fixture`] calls are equal
/// in every field the tests compare (`world`, `gpu_cells`, `meshes`, `camera`, lights, sprites,
/// decals); the registry's revision counters differ by design (one process-wide counter, never
/// reaching GPU output). No `Rng` seeded from time, no `HashMap` iteration reaching the output.
pub struct Fixture {
    pub id: FixtureId,
    pub world: World,
    /// Packed cells with the light bake (`manifold_light::bake(&world, &BakeConfig::default())`).
    pub gpu_cells: Vec<GpuCell>,
    /// Starts as [`AssetRegistry::empty`]; meshes, texture layers and material overrides added in code.
    pub registry: AssetRegistry,
    /// `registry.build_gpu_frame(&world, &placements)` for the fixture's placements (empty frame when none).
    pub meshes: MeshGpuFrame,
    pub camera: Camera,
    pub sky: SkySettings,
    pub fog_color: [f32; 3],
    pub fog_density: f32,
    pub light_color: [f32; 3],
    /// Fixed for every frame of every case (flicker and cloud drift are functions of it).
    pub time_secs: f32,
    pub dynamic_lights: Vec<DynamicLightInput>,
    pub flashlight: FlashlightState,
    pub sprites: Vec<SpriteInst>,
    pub placed_decals: Vec<PlacedDecal>,
    pub post: PostEffectsState,
}

impl Fixture {
    /// The frame's scene (`hud: None`, `hud_overlay_rgba: None`, `view_player: 0`).
    pub fn scene(&self, reset_history: bool) -> FrameScene<'_> {
        FrameScene {
            world: Some(&self.world),
            camera: self.camera,
            flashlight: self.flashlight,
            sprites: &self.sprites,
            meshes: (!self.meshes.instances.is_empty()).then_some(&self.meshes),
            dynamic_lights: &self.dynamic_lights,
            sky: self.sky,
            fog_color: self.fog_color,
            fog_density: self.fog_density,
            light_color: self.light_color,
            time_secs: self.time_secs,
            post: self.post,
            hud: None,
            hud_overlay_rgba: None,
            hud_overlay_revision: None,
            hud_overlay_dirty: None,
            reset_history,
            view_player: 0,
        }
    }
}

/// Build one of the six deterministic code-only fixtures.
pub fn fixture(id: FixtureId) -> Fixture {
    match id {
        FixtureId::RoomLights => build_room_lights(),
        FixtureId::CourtyardSun => build_courtyard_sun(),
        FixtureId::Portals => build_portals(),
        FixtureId::Meshes => build_meshes(),
        FixtureId::Materials => build_materials(),
        FixtureId::Dynamic => build_dynamic(),
    }
}

/// Final RGBA8 frame (output size `width` x `height`) and the raw bytes of the resolved HDR target
/// (`Rgba16Float`, traced size `resolved_size`, 8 bytes per texel, rows tightly packed) after the
/// last frame. The traced size equals the output size for `Bilinear` and debug views and is smaller
/// for `TsrRcas` (171 x 96 for 256 x 144 at `QualityPreset::Quality`).
pub struct FixtureFrame {
    pub rgba: Vec<u8>,
    pub resolved: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub resolved_size: (u32, u32),
}

/// Upload everything `f` needs into `renderer` (the same calls, in the same order, that
/// `manifold shot` makes: cells, mesh texture arrays, large mesh texture arrays, material
/// overrides, VFX atlases, placed decals).
pub fn upload_fixture(ctx: &GpuContext, renderer: &mut Renderer, f: &Fixture) {
    renderer.upload_cells(&ctx.device, &ctx.queue, &f.gpu_cells);
    if !f.registry.mesh_textures.is_empty() {
        renderer.upload_mesh_textures(&ctx.device, &ctx.queue, &f.registry.mesh_textures);
    }
    if !f.registry.large_mesh_textures.is_empty() {
        renderer.upload_large_mesh_textures(&ctx.device, &ctx.queue, &f.registry.large_mesh_textures);
    }
    if f.registry.has_material_overrides() {
        renderer.upload_material_overrides(&ctx.device, &ctx.queue, &f.registry);
    }
    renderer.upload_vfx_atlases(&ctx.device, &ctx.queue, &f.registry);
    renderer.upload_placed_decals(&ctx.device, &ctx.queue, &f.placed_decals);
}

/// Render `frames.max(1)` frames of `f` (0 renders one; never panics) with `renderer` as it is
/// configured, the first with `reset_history: true`, after putting the renderer's frame counter
/// and previous camera back to their just-created state (`frame_index = 0`, `prev_camera = None`),
/// so a frame depends only on the fixture, the config and `frames`, never on what the renderer
/// drew before.
pub fn render_fixture_with(ctx: &GpuContext, renderer: &mut Renderer, f: &Fixture, frames: u32) -> FixtureFrame {
    renderer.frame_index = 0;
    renderer.prev_camera = None;
    let n = frames.max(1);
    let mut rgba = Vec::new();
    let mut width = 0;
    let mut height = 0;
    for i in 0..n {
        let scene = f.scene(i == 0);
        let (bytes, w, h) = renderer.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
        rgba = bytes;
        width = w;
        height = h;
    }
    let (resolved, rw, rh) =
        test_support::read_resolved_raw(renderer, &ctx.device, &ctx.queue).expect("resolved HDR target after render");
    FixtureFrame { rgba, resolved, width, height, resolved_size: (rw, rh) }
}

/// Create a fresh renderer ([`test_support::renderer_for`]), [`upload_fixture`], and
/// [`render_fixture_with`].
pub fn render_fixture(ctx: &GpuContext, f: &Fixture, config: RenderConfig, frames: u32) -> FixtureFrame {
    let mut renderer = test_support::renderer_for(ctx, config);
    upload_fixture(ctx, &mut renderer, f);
    render_fixture_with(ctx, &mut renderer, f, frames)
}

/// 64-bit FNV-1a (`0xcbf2_9ce4_8422_2325`, prime `0x0000_0100_0000_01B3`).
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// One line of `manifold look-hashes`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LookCase {
    pub fixture: FixtureId,
    pub quality: RayQuality,
    pub view: DebugView,
    pub upscale: UpscaleMode,
    pub frames: u32,
}

/// The fixed case list, in order: for each fixture in [`ALL_FIXTURES`] (or only `only`):
/// for quality in `[Off, Low, High, Ultra]`, for view in `[None, Albedo, Normal]`: `Bilinear`,
/// 1 frame; then one case `High`, `None`, `UpscaleMode::TsrRcas`, 4 frames. 13 cases per fixture,
/// 78 in all.
pub fn look_cases(only: Option<FixtureId>) -> Vec<LookCase> {
    let ids: &[FixtureId] = match only {
        Some(ref id) => std::slice::from_ref(id),
        None => &ALL_FIXTURES,
    };
    let mut out = Vec::with_capacity(ids.len() * 13);
    for &fixture in ids {
        for quality in [RayQuality::Off, RayQuality::Low, RayQuality::High, RayQuality::Ultra] {
            for view in [DebugView::None, DebugView::Albedo, DebugView::Normal] {
                out.push(LookCase { fixture, quality, view, upscale: UpscaleMode::Bilinear, frames: 1 });
            }
        }
        out.push(LookCase {
            fixture,
            quality: RayQuality::High,
            view: DebugView::None,
            upscale: UpscaleMode::TsrRcas,
            frames: 4,
        });
    }
    out
}

/// The [`RenderConfig`] of a [`LookCase`] with explicit [`ShadingModel`].
pub fn look_config_for(case: &LookCase, shading: ShadingModel) -> RenderConfig {
    RenderConfig {
        quality: case.quality,
        upscale_mode: case.upscale,
        quality_preset: QualityPreset::Quality,
        output_size: LOOK_SIZE,
        debug_view: case.view,
        shading,
        ..RenderConfig::default()
    }
}

/// The [`RenderConfig`] of a [`LookCase`]: `quality`, `upscale_mode`, `debug_view`,
/// `output_size: LOOK_SIZE`, `quality_preset: QualityPreset::Quality`, `..RenderConfig::default()`.
pub fn look_config(case: &LookCase) -> RenderConfig {
    look_config_for(case, ShadingModel::Stylised)
}

fn quality_snake(q: RayQuality) -> &'static str {
    match q {
        RayQuality::Off => "off",
        RayQuality::Low => "low",
        RayQuality::High => "high",
        RayQuality::Ultra => "ultra",
    }
}

fn view_snake(v: DebugView) -> &'static str {
    match v {
        DebugView::None => "none",
        DebugView::Albedo => "albedo",
        DebugView::Normal => "normal",
        DebugView::CellId => "cell_id",
        DebugView::Distance => "distance",
        DebugView::PortalSteps => "portal_steps",
        DebugView::DiffuseIrradiance => "diffuse_irradiance",
        DebugView::SpecularEmissive => "specular_emissive",
        DebugView::MotionVectors => "motion_vectors",
        DebugView::Depth => "depth",
        DebugView::WalkCost => "walk_cost",
        DebugView::Probes => "probes",
    }
}

fn upscale_snake(u: UpscaleMode) -> &'static str {
    match u {
        UpscaleMode::Auto => "auto",
        UpscaleMode::Dlss => "dlss",
        UpscaleMode::TsrRcas => "tsr_rcas",
        UpscaleMode::MetalFx => "metalfx",
        UpscaleMode::Bilinear => "bilinear",
    }
}

/// `"<fixture> <shading> <quality> <view> <upscale> <frames> rgba=<16 hex> resolved=<16 hex>"`.
pub fn look_hash_line_for(case: &LookCase, shading: ShadingModel, frame: &FixtureFrame) -> String {
    format!(
        "{} {} {} {} {} {} rgba={:016x} resolved={:016x}",
        case.fixture.name(),
        shading.name(),
        quality_snake(case.quality),
        view_snake(case.view),
        upscale_snake(case.upscale),
        case.frames,
        fnv1a64(&frame.rgba),
        fnv1a64(&frame.resolved),
    )
}

/// `"<fixture> stylised <quality> <view> <upscale> <frames> rgba=<16 hex> resolved=<16 hex>"`.
pub fn look_hash_line(case: &LookCase, frame: &FixtureFrame) -> String {
    look_hash_line_for(case, ShadingModel::Stylised, frame)
}

/// EV100 used by physical [`run_look_hashes_for`] cases (`P = 1.0`, matching stylised display).
pub const PHYSICAL_LOOK_EV100: f32 = crate::env::EV100_UNITY;

/// Render every case of [`look_cases`] under `shading`: one renderer per fixture (created once,
/// physical pipelines prepared once when `shading == ShadingModel::Physical`, reused for its 13
/// cases), lines in case order.
pub fn run_look_hashes_for(ctx: &GpuContext, only: Option<FixtureId>, shading: ShadingModel) -> Vec<String> {
    let cases = look_cases(only);
    let mut lines = Vec::with_capacity(cases.len());
    let mut current: Option<(FixtureId, Fixture, Renderer)> = None;
    for case in cases {
        if current.as_ref().is_none_or(|(id, _, _)| *id != case.fixture) {
            let mut f = fixture(case.fixture);
            if shading == ShadingModel::Physical {
                f.post.exposure_mode = manifold_core::view::ExposureMode::Manual { ev100: PHYSICAL_LOOK_EV100 };
            }
            let mut r = test_support::renderer_for(ctx, look_config_for(&case, shading));
            upload_fixture(ctx, &mut r, &f);
            current = Some((case.fixture, f, r));
        }
        let (_, f, r) = current.as_mut().unwrap();
        r.config = look_config_for(&case, shading);
        let frame = render_fixture_with(ctx, r, f, case.frames);
        lines.push(look_hash_line_for(&case, shading, &frame));
    }
    lines
}

/// Render every case of [`look_cases`] in [`ShadingModel::Stylised`]: one renderer per fixture
/// (created once, reused for its 13 cases with `renderer.config = look_config(case)` before
/// each), lines in case order.
pub fn run_look_hashes(ctx: &GpuContext, only: Option<FixtureId>) -> Vec<String> {
    run_look_hashes_for(ctx, only, ShadingModel::Stylised)
}

fn default_light_color() -> [f32; 3] {
    FrameScene::default().light_color
}

fn default_fog_color() -> [f32; 3] {
    FrameScene::default().fog_color
}

fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1.0e-12);
    [v[0] / l, v[1] / l, v[2] / l]
}

fn base_fixture(id: FixtureId, world: World, camera: Camera) -> Fixture {
    let bake_res = bake(&world, &BakeConfig::default());
    let gpu_cells = pack_cells(&world, &bake_res);
    let sky = world.meta.sky;
    let fog_color = world.meta.fog_color;
    let fog_density = world.meta.fog_density;
    let light_color = world.meta.light_color;
    Fixture {
        id,
        world,
        gpu_cells,
        registry: AssetRegistry::empty(),
        meshes: MeshGpuFrame::default(),
        camera,
        sky,
        fog_color,
        fog_density,
        light_color,
        time_secs: 0.0,
        dynamic_lights: Vec::new(),
        flashlight: FlashlightState::default(),
        sprites: Vec::new(),
        placed_decals: Vec::new(),
        post: PostEffectsState::default(),
    }
}

/// `room_lights`: 4x3 closed room (`ceil = 1.5`), pillar at `(2, 1)` corner 0, `EXIT_SIGN` decor
/// on `(2, 2)` north wall, `PUDDLE` floor decal at `(1, 1)`, `BRICK` wall at `(3, 1)`, 3 `On` +
/// 1 `Flicker` luminaire (`time_secs = 1.25`), `STAIN` placed decal on `(3, 2)` north wall.
/// Camera: cell `(0, 0)`, pos `[0.35, 0.35, EYE]`, yaw `0.62`, pitch `-0.12`.
fn build_room_lights() -> Fixture {
    let mut b = WorldBuilder::new();
    let p = b.euclidean_room(4, 3, 0.0, 1.5, mat::WHITE_TILE, mat::WALLPAPER, mat::CEIL_TILE, false, 0);
    b.pillar(p.at(2, 1), 0);
    b.set_decor(p.at(2, 2), 1, decor::EXIT_SIGN, 0);
    b.cell_mut(p.at(1, 1)).decal = decal::PUDDLE;
    b.cell_mut(p.at(3, 1)).wall_mat = mat::BRICK;
    b.cell_mut(p.at(1, 1)).light = Light::On;
    b.cell_mut(p.at(3, 2)).light = Light::On;
    b.cell_mut(p.at(3, 0)).light = Light::On;
    b.cell_mut(p.at(1, 2)).light = Light::Flicker;

    let sky = SkySettings { enabled: false, ..SkySettings::default() };
    let world = b.finish(LevelMeta {
        name: "fixture room_lights".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky,
        fog_color: default_fog_color(),
        fog_density: 0.02,
        light_color: default_light_color(),
        spawn: Pose::new(p.at(0, 0), 0.35, 0.35, 0.62),
        ..LevelMeta::default()
    });
    let camera = Camera { cell: p.at(0, 0), pos: [0.35, 0.35, EYE], yaw: 0.62, pitch: -0.12, ..Camera::default() };
    let placed_decals = vec![PlacedDecal {
        cell: p.at(3, 2),
        surface: DecalSurface::Wall(1),
        pos: [0.5, 0.75],
        size: [0.45, 0.45],
        rotation: 0.0,
        decal: decal::STAIN,
        tint: [1.0; 4],
    }];
    let mut f = base_fixture(FixtureId::RoomLights, world, camera);
    f.time_secs = 1.25;
    f.placed_decals = placed_decals;
    f
}

/// `courtyard_sun`: 5x5 open-sky courtyard (`ceil = 3.0`) with `open_boundary` on outer edges,
/// linked along two north cells `(1, 4)` and `(2, 4)` to a 3x2 roofed room (`ceil = 1.5`,
/// unlit), one pillar at `(3, 2)` corner 0, sun `normalize([0.45, -0.35, 0.82])`, fog `0.03`.
/// Camera: cell `(2, 0)`, pos `[0.45, 0.35, EYE]`, yaw `FRAC_PI_2`, pitch `0.08`.
fn build_courtyard_sun() -> Fixture {
    let mut b = WorldBuilder::new();
    let patch = b.euclidean_room(5, 5, 0.0, 3.0, mat::COBBLESTONE, mat::BRICK, mat::CEIL_TILE, true, 0);
    let room = b.euclidean_room(3, 2, 0.0, 1.5, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, false, 0);
    b.link_ex(patch.at(1, 4), 1, room.at(0, 0), 3, EdgeKind::Open, false, 0.0);
    b.link_ex(patch.at(2, 4), 1, room.at(1, 0), 3, EdgeKind::Open, false, 0.0);
    b.open_boundary(&patch);
    b.pillar(patch.at(3, 2), 0);

    // The fixture keeps the 2.6 sun it was tuned with (the default has been 2.0 since issue 102).
    let sky = SkySettings {
        enabled: true,
        sun_dir: normalize3([0.45, -0.35, 0.82]),
        sun_intensity: 2.6,
        ..SkySettings::default()
    };
    let world = b.finish(LevelMeta {
        name: "fixture courtyard_sun".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky,
        fog_color: default_fog_color(),
        fog_density: 0.03,
        light_color: default_light_color(),
        spawn: Pose::new(patch.at(2, 0), 0.45, 0.35, std::f32::consts::FRAC_PI_2),
        ..LevelMeta::default()
    });
    let camera = Camera {
        cell: patch.at(2, 0),
        pos: [0.45, 0.35, EYE],
        yaw: std::f32::consts::FRAC_PI_2,
        pitch: 0.08,
        ..Camera::default()
    };
    base_fixture(FixtureId::CourtyardSun, world, camera)
}

/// `portals`: three 3x3 rooms A (`0..9`), B (`9..18`), C (`18..27`), built in that order with
/// `euclidean_room` (which calls `grid(3, 3)`). A `(1, 2)` edge 1 -> B `(0, 1)` edge 2 (90° turn);
/// A `(2, 1)` edge 0 -> C `(0, 1)` edge 2 (`flip = true`, mirrored doorway). Two `Light::On` cells
/// per room. Camera: room A `(0, 0)`, pos `[0.35, 0.35, EYE]`, yaw `FRAC_PI_4`, pitch `-0.04`.
fn build_portals() -> Fixture {
    let mut b = WorldBuilder::new();
    let a = b.euclidean_room(3, 3, 0.0, 1.6, mat::WHITE_TILE, mat::PLASTER, mat::CEIL_TILE, false, 0);
    let rb = b.euclidean_room(3, 3, 0.0, 1.6, mat::PARQUET_WOOD, mat::BRICK, mat::CEIL_TILE, false, 0);
    let rc = b.euclidean_room(3, 3, 0.0, 1.6, mat::CHECKER_TILE, mat::SCIFI_HULL, mat::CEIL_TILE, false, 0);
    debug_assert_eq!(rb.base, PORTALS_ROOM_B.start);
    debug_assert_eq!(rc.base, PORTALS_ROOM_C.start);

    b.link_ex(a.at(1, 2), 1, rb.at(0, 1), 2, EdgeKind::Open, false, 0.0);
    b.link_ex(a.at(2, 1), 0, rc.at(0, 1), 2, EdgeKind::Open, true, 0.0);

    b.cell_mut(a.at(0, 2)).light = Light::On;
    b.cell_mut(a.at(2, 0)).light = Light::On;
    b.cell_mut(rb.at(1, 1)).light = Light::On;
    b.cell_mut(rb.at(2, 1)).light = Light::On;
    b.cell_mut(rc.at(1, 1)).light = Light::On;
    b.cell_mut(rc.at(2, 1)).light = Light::On;

    let sky = SkySettings { enabled: false, ..SkySettings::default() };
    let world = b.finish(LevelMeta {
        name: "fixture portals".into(),
        geometry_mode: GeometryMode::NonEuclidean,
        sky,
        fog_color: default_fog_color(),
        fog_density: 0.0,
        light_color: default_light_color(),
        spawn: Pose::new(a.at(0, 0), 0.35, 0.35, std::f32::consts::FRAC_PI_4),
        ..LevelMeta::default()
    });
    let camera = Camera {
        cell: a.at(0, 0),
        pos: [0.35, 0.35, EYE],
        yaw: std::f32::consts::FRAC_PI_4,
        pitch: -0.04,
        ..Camera::default()
    };
    base_fixture(FixtureId::Portals, world, camera)
}

fn single_root_node() -> Vec<MeshNode> {
    vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])]
}

/// 256 x 256 RGBA8 checker of 8 x 8 tiles (32 x 32 texels each), alternating opaque teal and
/// transparent holes for the alpha-cut card in [`FixtureId::Meshes`].
fn alpha_checker_256() -> Vec<u8> {
    let side = MESH_TEX_SIZE as usize;
    let mut rgba = vec![0u8; side * side * 4];
    for y in 0..side {
        for x in 0..side {
            let opaque = ((x / 32) + (y / 32)).is_multiple_of(2);
            let o = (y * side + x) * 4;
            rgba[o] = 56;
            rgba[o + 1] = 186;
            rgba[o + 2] = 132;
            rgba[o + 3] = if opaque { 255 } else { 0 };
        }
    }
    rgba
}

/// `meshes`: 4x4 closed room (`ceil = 2.0`), two `Light::On` cells, 7 world meshes (box rough 0.8,
/// spheres rough 0.1 / 0.6 / 0.9, metallic sphere rough 0.3, alpha-cut checker card, emissive box
/// emit 0.8) + 1 held view model. Camera: cell `(0, 0)`, pos `[0.35, 0.35, EYE]`, yaw `0.785`,
/// pitch `-0.18`.
fn build_meshes() -> Fixture {
    let mut b = WorldBuilder::new();
    let p = b.euclidean_room(4, 4, 0.0, 2.0, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, false, 0);
    b.cell_mut(p.at(1, 2)).light = Light::On;
    b.cell_mut(p.at(2, 1)).light = Light::On;

    let sky = SkySettings { enabled: false, ..SkySettings::default() };
    let world = b.finish(LevelMeta {
        name: "fixture meshes".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky,
        fog_color: default_fog_color(),
        fog_density: 0.0,
        light_color: default_light_color(),
        spawn: Pose::new(p.at(0, 0), 0.35, 0.35, 0.785),
        ..LevelMeta::default()
    });
    let camera = Camera { cell: p.at(0, 0), pos: [0.35, 0.35, EYE], yaw: 0.785, pitch: -0.18, ..Camera::default() };

    let mut reg = AssetRegistry::empty();

    let add_simple = |reg: &mut AssetRegistry, id: &str, pb: PartBuilder, textures: Vec<Vec<u8>>, h: f32| {
        let asset = MeshAsset::finish_full(
            id,
            "fixture",
            "fixture",
            CoordSpace::ManifoldZUp,
            single_root_node(),
            vec![pb.finish()],
            Vec::new(),
            textures,
            h,
        );
        reg.add_mesh(asset, false).expect("add fixture mesh");
    };

    // 1. Matte box (rough 0.8).
    let mut pb = PartBuilder::new(0);
    pb.add_box([-0.22, -0.22, 0.0], [0.22, 0.22, 0.48], [0.76, 0.34, 0.24, 1.0], 0.8, 0.0);
    add_simple(&mut reg, "fx_box", pb, Vec::new(), 0.48);

    // 2-4. Three spheres at roughness 0.1, 0.6, 0.9.
    for (id, color, rough) in [
        ("fx_sphere_gloss", [0.88, 0.88, 0.92, 1.0], 0.1),
        ("fx_sphere_mid", [0.28, 0.66, 0.86, 1.0], 0.6),
        ("fx_sphere_matte", [0.84, 0.70, 0.28, 1.0], 0.9),
    ] {
        let mut pb = PartBuilder::new(0);
        pb.add_uv_sphere([0.0, 0.0, 0.18], 0.18, 16, 24, color, rough, 0.0);
        add_simple(&mut reg, id, pb, Vec::new(), 0.36);
    }

    // 5. Metallic sphere (metallic 1.0, rough 0.3).
    let mut pb = PartBuilder::new(0);
    pb.set_metallic(1.0);
    pb.add_uv_sphere([0.0, 0.0, 0.18], 0.18, 16, 24, [0.94, 0.80, 0.46, 1.0], 0.3, 0.0);
    add_simple(&mut reg, "fx_sphere_metal", pb, Vec::new(), 0.36);

    // 6. Upright 0.6 x 0.6 alpha-cut card facing SW toward the camera (both sides so it reads cleanly).
    let mut pb = PartBuilder::new(0);
    pb.set_texture(0);
    pb.set_alpha_cutoff(0.5);
    let q = [[-0.3, 0.3, 0.0], [0.3, -0.3, 0.0], [0.3, -0.3, 0.6], [-0.3, 0.3, 0.6]];
    let uvs = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];
    let n_sw = normalize3([-1.0, -1.0, 0.0]);
    pb.add_quad_uv(q, uvs, n_sw, [1.0; 4], 0.65, 0.0);
    add_simple(&mut reg, "fx_alpha_card", pb, vec![alpha_checker_256()], 0.6);

    // 7. Emissive box (emit 0.8).
    let mut pb = PartBuilder::new(0);
    pb.add_box([-0.18, -0.18, 0.0], [0.18, 0.18, 0.38], [0.98, 0.56, 0.18, 1.0], 0.5, 0.8);
    add_simple(&mut reg, "fx_emit_box", pb, Vec::new(), 0.38);

    // 8. View model held in front of the camera (same convention as tests/gpu_view_model_sun.rs).
    let mut pb = PartBuilder::new(0);
    pb.add_box([-0.08, -0.035, 0.0], [0.22, 0.035, 0.075], [0.48, 0.52, 0.60, 1.0], 0.45, 0.0);
    add_simple(&mut reg, "fx_viewmodel", pb, Vec::new(), 0.075);

    let (f, r, u) = camera.basis();
    let vm_p = [0, 1, 2].map(|k| camera.pos[k] + f[k] * 0.25 + r[k] * 0.11 - u[k] * 0.10);
    let vm_pose = Pose { cell: camera.cell, x: vm_p[0], y: vm_p[1], yaw: camera.yaw, mirror: camera.mirror };

    let placements = vec![
        MeshPlacement { mesh_id: "fx_box", pose: Pose::new(p.at(1, 2), 0.35, 0.65, 0.25), ..Default::default() },
        MeshPlacement {
            mesh_id: "fx_sphere_gloss",
            pose: Pose::new(p.at(1, 1), 0.45, 0.82, 0.0),
            ..Default::default()
        },
        MeshPlacement { mesh_id: "fx_sphere_mid", pose: Pose::new(p.at(1, 1), 0.85, 0.45, 0.0), ..Default::default() },
        MeshPlacement {
            mesh_id: "fx_sphere_matte",
            pose: Pose::new(p.at(2, 1), 0.45, 0.35, 0.0),
            ..Default::default()
        },
        MeshPlacement {
            mesh_id: "fx_sphere_metal",
            pose: Pose::new(p.at(2, 2), 0.30, 0.55, 0.0),
            ..Default::default()
        },
        MeshPlacement { mesh_id: "fx_alpha_card", pose: Pose::new(p.at(2, 2), 0.72, 0.25, 0.0), ..Default::default() },
        MeshPlacement { mesh_id: "fx_emit_box", pose: Pose::new(p.at(2, 3), 0.55, 0.30, 0.4), ..Default::default() },
        MeshPlacement {
            mesh_id: "fx_viewmodel",
            pose: vm_pose,
            z_offset: vm_p[2],
            tilt: MeshTilt::new(camera.pitch, camera.roll),
            view_model: true,
            ..Default::default()
        },
    ];
    let meshes = reg.build_gpu_frame(&world, &placements);

    let mut f = base_fixture(FixtureId::Meshes, world, camera);
    f.registry = reg;
    f.meshes = meshes;
    f
}

fn override_stripes_64() -> AtlasImage {
    let side = 64u32;
    let mut rgba = vec![0u8; (side * side * 4) as usize];
    for y in 0..side {
        for x in 0..side {
            let stripe = (x / 8).is_multiple_of(2);
            let o = ((y * side + x) * 4) as usize;
            let c: [u8; 4] = if stripe { [196, 146, 98, 255] } else { [112, 76, 48, 255] };
            rgba[o..o + 4].copy_from_slice(&c);
        }
    }
    AtlasImage { width: side, height: side, rgba }
}

fn override_sine_normal_64() -> AtlasImage {
    let side = 64u32;
    let mut rgba = vec![0u8; (side * side * 4) as usize];
    for y in 0..side {
        for x in 0..side {
            let phase = (x as f32 / side as f32) * std::f32::consts::TAU * 4.0;
            let nx = 0.45 * phase.cos();
            let nz = (1.0 - nx * nx).sqrt();
            let o = ((y * side + x) * 4) as usize;
            rgba[o] = ((nx * 0.5 + 0.5) * 255.0).round() as u8;
            rgba[o + 1] = 128;
            rgba[o + 2] = ((nz * 0.5 + 0.5) * 255.0).round() as u8;
            rgba[o + 3] = 255;
        }
    }
    AtlasImage { width: side, height: side, rgba }
}

fn override_flat_orm_64(occ: u8, rough: u8, metal: u8) -> AtlasImage {
    let side = 64u32;
    let mut rgba = vec![0u8; (side * side * 4) as usize];
    for px in rgba.as_chunks_mut::<4>().0 {
        *px = [occ, rough, metal, 255];
    }
    AtlasImage { width: side, height: side, rgba }
}

fn override_checker_64() -> AtlasImage {
    let side = 64u32;
    let mut rgba = vec![0u8; (side * side * 4) as usize];
    for y in 0..side {
        for x in 0..side {
            let light = ((x / 8) + (y / 8)).is_multiple_of(2);
            let o = ((y * side + x) * 4) as usize;
            let c: [u8; 4] = if light { [220, 120, 72, 255] } else { [52, 84, 152, 255] };
            rgba[o..o + 4].copy_from_slice(&c);
        }
    }
    AtlasImage { width: side, height: side, rgba }
}

/// `materials`: 4x3 closed room (`ceil = 1.6`), concrete floor with a `GRASS_TURF` floor-blend
/// band across row 1, `MIRROR` on the north wall (`(1, 2)` and `(2, 2)`), `WOOD_PLANKS` override
/// on `(0, 1)` and `(3, 1)` walls, game material `GAME_MATERIAL_FIRST + 2` (130) on `(1, 2)` and
/// `(2, 2)` floors with checker albedo + emissive `[0.2, 0.05, 0.0]`.
/// Camera: cell `(1, 0)`, pos `[0.95, 0.35, EYE]`, yaw `FRAC_PI_2`, pitch `-0.22`.
fn build_materials() -> Fixture {
    let mut b = WorldBuilder::new();
    let p = b.euclidean_room(4, 3, 0.0, 1.6, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, false, 0);
    b.paint_floor_band(&p, &[[0.2, 1.35], [3.8, 1.35]], 0.35, mat::GRASS_TURF);

    let game_mat = GAME_MATERIAL_FIRST + 2;
    b.cell_mut(p.at(1, 2)).floor_mat = game_mat;
    b.cell_mut(p.at(2, 2)).floor_mat = game_mat;
    b.cell_mut(p.at(1, 2)).wall_mat = mat::MIRROR;
    b.cell_mut(p.at(2, 2)).wall_mat = mat::MIRROR;
    b.cell_mut(p.at(0, 1)).wall_mat = mat::WOOD_PLANKS;
    b.cell_mut(p.at(3, 1)).wall_mat = mat::WOOD_PLANKS;
    b.cell_mut(p.at(0, 2)).wall_mat = mat::WOOD_PLANKS;
    b.cell_mut(p.at(3, 2)).wall_mat = mat::WOOD_PLANKS;
    b.cell_mut(p.at(1, 1)).light = Light::On;
    b.cell_mut(p.at(2, 1)).light = Light::On;

    let mut reg = AssetRegistry::empty();
    let mut wood = MaterialOverride::new(override_stripes_64());
    wood.normal = Some(override_sine_normal_64());
    wood.orm = Some(override_flat_orm_64(255, 128, 0));
    reg.set_material_override(mat::WOOD_PLANKS, wood).expect("set wood override");

    let mut custom = MaterialOverride::new(override_checker_64());
    custom.emissive = [0.2, 0.05, 0.0];
    custom.emissive_strength = 1.0;
    reg.set_material_override(game_mat, custom).expect("set game material override");

    let sky = SkySettings { enabled: false, ..SkySettings::default() };
    let world = b.finish(LevelMeta {
        name: "fixture materials".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky,
        fog_color: default_fog_color(),
        fog_density: 0.0,
        light_color: default_light_color(),
        spawn: Pose::new(p.at(1, 0), 0.95, 0.35, std::f32::consts::FRAC_PI_2),
        ..LevelMeta::default()
    });
    let camera = Camera {
        cell: p.at(1, 0),
        pos: [0.95, 0.35, EYE],
        yaw: std::f32::consts::FRAC_PI_2,
        pitch: -0.22,
        ..Camera::default()
    };
    let mut f = base_fixture(FixtureId::Materials, world, camera);
    f.registry = reg;
    f
}

/// `dynamic`: 5x3 unlit closed room (`ceil = 1.8`), warm point light + cool spotlight, enabled
/// flashlight, and 4 sprites (kinds 0-3, one glowing, one tinted).
/// Camera: cell `(0, 1)`, pos `[0.35, 0.5, EYE]`, yaw `0.0`, pitch `-0.10`.
fn build_dynamic() -> Fixture {
    let mut b = WorldBuilder::new();
    let p = b.euclidean_room(5, 3, 0.0, 1.8, mat::CONCRETE, mat::BRICK, mat::CEIL_TILE, false, 0);

    let sky = SkySettings { enabled: false, ..SkySettings::default() };
    let world = b.finish(LevelMeta {
        name: "fixture dynamic".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky,
        fog_color: default_fog_color(),
        fog_density: 0.0,
        light_color: default_light_color(),
        spawn: Pose::new(p.at(0, 1), 0.35, 0.5, 0.0),
        ..LevelMeta::default()
    });
    let camera = Camera { cell: p.at(0, 1), pos: [0.35, 0.5, EYE], yaw: 0.0, pitch: -0.1, ..Camera::default() };
    let dynamic_lights = vec![
        DynamicLightInput {
            cell: p.at(2, 1),
            pos: [0.5, 0.5, 1.2],
            color: [1.0, 0.72, 0.38],
            intensity: 2.4,
            radius: 3.0,
            spot_dir: [0.0, 0.0, 0.0],
            spot_cos: 0.0,
            ..DynamicLightInput::default()
        },
        DynamicLightInput {
            cell: p.at(3, 1),
            pos: [0.5, 0.5, 1.5],
            color: [0.35, 0.72, 1.0],
            intensity: 3.0,
            radius: 3.5,
            spot_dir: normalize3([0.35, 0.0, -0.94]),
            spot_cos: 0.8,
            ..DynamicLightInput::default()
        },
    ];
    let flashlight = FlashlightState { enabled: true, ..FlashlightState::default() };
    let sprites = vec![
        SpriteInst {
            cell: p.at(1, 1),
            pos: [0.65, 0.25, 0.25],
            half_width: 0.22,
            height: 0.45,
            kind: 0,
            glow: 0.6,
            ..SpriteInst::default()
        },
        SpriteInst {
            cell: p.at(2, 1),
            pos: [0.35, 0.75, 0.30],
            half_width: 0.24,
            height: 0.50,
            kind: 1,
            tint: [0.35, 0.90, 1.0],
            ..SpriteInst::default()
        },
        SpriteInst {
            cell: p.at(2, 2),
            pos: [0.60, 0.25, 0.25],
            half_width: 0.22,
            height: 0.46,
            kind: 2,
            ..SpriteInst::default()
        },
        SpriteInst {
            cell: p.at(3, 1),
            pos: [0.45, 0.45, 0.28],
            half_width: 0.24,
            height: 0.50,
            kind: 3,
            ..SpriteInst::default()
        },
    ];
    let mut f = base_fixture(FixtureId::Dynamic, world, camera);
    f.dynamic_lights = dynamic_lights;
    f.flashlight = flashlight;
    f.sprites = sprites;
    f
}
