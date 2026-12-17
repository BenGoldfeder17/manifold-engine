//! Shared scene of the issue 113 and 114 GPU tests: an open-sky yard whose floor is smooth on the
//! west columns and rough on the east ones, with a roofed room (same smooth floor) off its north side.
#![allow(dead_code)]

use manifold_assets::{AssetRegistry, AtlasImage, MaterialOverride};
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::{EYE, mat};
use manifold_core::gpu::{GpuCell, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{EdgeKind, GeometryMode, LevelMeta, SkySettings, World};
use manifold_light::{BakeConfig, bake};
use manifold_render::test_support::{LightTargets, manual_exposure, read_light_targets, renderer_for};
use manifold_render::{
    FrameScene, GBufferSample, GpuContext, PhysicalOptions, QualityPreset, RayQuality, RenderConfig, Renderer,
    ShadingModel, UpscaleMode,
};

pub const W: u32 = 160;
pub const H: u32 = 90;
/// Smooth dielectric floor (roughness about 0.08).
pub const MAT_SMOOTH: u8 = 200;
/// Rough dielectric floor (roughness 0.8).
pub const MAT_ROUGH: u8 = 201;
pub const YARD: u32 = 6;
/// Yard columns `x >= ROUGH_FROM` have the rough floor.
pub const ROUGH_FROM: u32 = 4;

pub struct Scene {
    pub world: World,
    pub cells: Vec<GpuCell>,
    pub registry: AssetRegistry,
    pub yard_base: u32,
    pub room_base: u32,
    /// In the yard, looking north along the smooth floor with the rough columns to the right.
    pub yard_camera: Camera,
    /// In the roofed room, looking north, away from the door to the yard.
    pub room_camera: Camera,
}

fn flat_override(albedo_byte: u8, rough_byte: u8) -> MaterialOverride {
    let alb = AtlasImage { width: 4, height: 4, rgba: [albedo_byte, albedo_byte, albedo_byte, 255].repeat(16) };
    let orm = AtlasImage { width: 4, height: 4, rgba: [255, rough_byte, 0, 255].repeat(16) };
    let mut ov = MaterialOverride::new(alb);
    ov.orm = Some(orm);
    ov
}

pub fn scene(sky: SkySettings) -> Scene {
    let mut b = WorldBuilder::new();
    let yard = b.euclidean_room(YARD, YARD, 0.0, 4.0, MAT_SMOOTH, mat::BRICK, mat::CEIL_TILE, true, 0);
    let room = b.euclidean_room(3, 3, 0.0, 1.5, MAT_SMOOTH, mat::PLASTER, mat::CEIL_TILE, false, 0);
    b.link_ex(yard.at(1, YARD - 1), 1, room.at(1, 0), 3, EdgeKind::Open, false, 0.0);
    b.open_boundary(&yard);
    for y in 0..YARD {
        for x in ROUGH_FROM..YARD {
            b.cell_mut(yard.at(x, y)).floor_mat = MAT_ROUGH;
        }
    }
    let world = b.finish(LevelMeta {
        name: "issue 113 yard".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky,
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let cells = pack_cells(&world, &bake(&world, &BakeConfig::default()));
    let mut registry = AssetRegistry::empty();
    registry.set_material_override(MAT_SMOOTH, flat_override(128, 20)).expect("smooth override");
    registry.set_material_override(MAT_ROUGH, flat_override(128, 204)).expect("rough override");
    let north = std::f32::consts::FRAC_PI_2;
    let yard_camera =
        Camera { cell: yard.at(2, 0), pos: [0.5, 0.3, EYE], yaw: north - 0.35, pitch: -0.22, ..Camera::default() };
    let room_camera =
        Camera { cell: room.at(1, 0), pos: [0.5, 0.4, EYE], yaw: north, pitch: -0.3, ..Camera::default() };
    Scene { world, cells, registry, yard_base: yard.at(0, 0), room_base: room.at(0, 0), yard_camera, room_camera }
}

pub fn default_sky() -> SkySettings {
    SkySettings { enabled: true, ..SkySettings::default() }
}

pub fn config(quality: RayQuality, physical: PhysicalOptions) -> RenderConfig {
    RenderConfig {
        quality,
        upscale_mode: UpscaleMode::Bilinear,
        quality_preset: QualityPreset::NativeAA,
        output_size: (W, H),
        shading: ShadingModel::Physical,
        physical,
        ..RenderConfig::default()
    }
}

impl Scene {
    /// Cell index of yard cell `(x, y)`.
    pub fn yard_at(&self, x: u32, y: u32) -> u32 {
        self.yard_base + y * YARD + x
    }

    pub fn is_yard(&self, cell: u32) -> bool {
        (self.yard_base..self.yard_base + YARD * YARD).contains(&cell)
    }

    /// Whether yard cell `cell` has the rough floor.
    pub fn is_rough_column(&self, cell: u32) -> bool {
        self.is_yard(cell) && (cell - self.yard_base) % YARD >= ROUGH_FROM
    }

    pub fn frame(&self, camera: Camera, reset: bool) -> FrameScene<'_> {
        FrameScene {
            world: Some(&self.world),
            camera,
            sky: self.world.meta.sky,
            fog_density: 0.0,
            post: manual_exposure(14.0),
            reset_history: reset,
            ..FrameScene::default()
        }
    }

    /// A fresh renderer for `cfg` after `frames` frames from `camera`.
    pub fn render(&self, ctx: &GpuContext, cfg: RenderConfig, camera: Camera, frames: u32) -> Renderer {
        let mut r = renderer_for(ctx, cfg);
        r.upload_cells(&ctx.device, &ctx.queue, &self.cells);
        r.upload_material_overrides(&ctx.device, &ctx.queue, &self.registry);
        for i in 0..frames.max(1) {
            let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &self.frame(camera, i == 0));
        }
        r
    }

    /// The light targets and G-buffer samples of `render`'s last frame.
    pub fn light(
        &self,
        ctx: &GpuContext,
        cfg: RenderConfig,
        camera: Camera,
        frames: u32,
    ) -> (LightTargets, Vec<GBufferSample>) {
        let r = self.render(ctx, cfg, camera, frames);
        let lt = read_light_targets(ctx, &r);
        let g = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer").samples;
        (lt, g)
    }
}

pub fn luma(px: [f32; 4]) -> f32 {
    0.2126 * px[0] + 0.7152 * px[1] + 0.0722 * px[2]
}

/// Indices of the floor pixels whose cell passes `keep`.
pub fn floor_pixels(g: &[GBufferSample], keep: impl Fn(u32) -> bool) -> Vec<usize> {
    g.iter().enumerate().filter(|(_, s)| s.surf == GBufferSample::SURF_FLOOR && keep(s.cell)).map(|(i, _)| i).collect()
}

pub fn mean_over(px: &[[f32; 4]], idx: &[usize], f: impl Fn([f32; 4]) -> f32) -> f32 {
    if idx.is_empty() {
        return 0.0;
    }
    (idx.iter().map(|&i| f64::from(f(px[i]))).sum::<f64>() / idx.len() as f64) as f32
}
