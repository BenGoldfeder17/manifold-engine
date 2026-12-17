//! Issue 115 follow-up: where physical mode's fixed cost goes in a level like the reporter's (a
//! 112x112-cell open-sky valley with about 3,600 mesh instances, traced at 360 rows with rays
//! off), and what `PhysicalOptions::performance()` and stopping probe updates save there. A
//! measurement: run with `--ignored --nocapture`.

use manifold_assets::{AssetRegistry, MeshGpuFrame, MeshPlacement};
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::{EYE, mat};
use manifold_core::gpu::pack_cells;
use manifold_core::view::Camera;
use manifold_core::world::{GeometryMode, LevelMeta, Pose, SkySettings, World};
use manifold_light::{BakeConfig, bake};
use manifold_render::test_support::{manual_exposure, physical_context_or_skip, renderer_for};
use manifold_render::{
    FrameScene, GpuContext, PassId, PhysicalOptions, RayQuality, RenderConfig, ShadingModel, UpscaleMode,
};

const N: u32 = 112;
const INSTANCES: usize = 3600;
/// The starter meshes scattered over the valley (trees, rocks, ferns and crates).
const MESHES: [&str; 6] = [
    "pine_tree",
    "oak_tree",
    "birch_tree",
    "boulder_rock",
    "giant_fern",
    "cargo_crate",
];

fn valley() -> (World, Camera) {
    let mut b = WorldBuilder::new();
    let patch = b.euclidean_room(N, N, 0.0, 8.0, mat::GRASS_TURF, mat::BRICK, mat::CEIL_TILE, true, 0);
    b.open_boundary(&patch);
    let at = patch.at(N / 2, N / 2);
    let world = b.finish(LevelMeta {
        name: "issue 115 forest".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky: SkySettings { enabled: true, ..SkySettings::default() },
        spawn: Pose::new(at, 0.5, 0.5, 0.3),
        ..LevelMeta::default()
    });
    let camera = Camera { cell: at, pos: [0.5, 0.5, EYE], yaw: 0.3, pitch: -0.05, ..Camera::default() };
    (world, camera)
}

/// `INSTANCES` placements at fixed pseudo-random spots (a small LCG, so every run is the same).
fn placements(world: &World) -> Vec<MeshPlacement<'static>> {
    let mut s = 0x2545_f491_u32;
    let mut next = move || {
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        s
    };
    let cells = world.cells.len() as u32;
    (0..INSTANCES)
        .map(|_| {
            let cell = next() % cells;
            let x = 0.15 + (next() % 1000) as f32 * 0.0007;
            let y = 0.15 + (next() % 1000) as f32 * 0.0007;
            let yaw = (next() % 6283) as f32 * 0.001;
            let mesh_id = MESHES[(next() as usize) % MESHES.len()];
            MeshPlacement { mesh_id, pose: Pose::new(cell, x, y, yaw), ..Default::default() }
        })
        .collect()
}

fn timed(
    ctx: &GpuContext,
    world: &World,
    camera: Camera,
    reg: &AssetRegistry,
    meshes: &MeshGpuFrame,
    cfg: RenderConfig,
    frames: u32,
) -> Vec<(PassId, f64)> {
    let cells = pack_cells(world, &bake(world, &BakeConfig::default()));
    let mut r = renderer_for(ctx, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &cells);
    r.upload_mesh_assets(&ctx.device, &ctx.queue, reg);
    r.set_gpu_timing(true);
    let mut sums: Vec<(PassId, f64)> = Vec::new();
    let mut n = 0u32;
    for i in 0..frames {
        let scene = FrameScene {
            world: Some(world),
            camera,
            meshes: Some(meshes),
            sky: world.meta.sky,
            post: manual_exposure(14.0),
            reset_history: i == 0,
            ..FrameScene::default()
        };
        let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
        if i >= frames / 2
            && let Some(pt) = r.gpu_pass_ms()
        {
            n += 1;
            for (id, ms) in pt.passes {
                match sums.iter_mut().find(|(k, _)| *k == id) {
                    Some(e) => e.1 += ms,
                    None => sums.push((id, ms)),
                }
            }
        }
    }
    for e in &mut sums {
        e.1 /= f64::from(n.max(1));
    }
    sums
}

fn report(label: &str, passes: &[(PassId, f64)]) -> f64 {
    let total: f64 = passes.iter().map(|p| p.1).sum();
    let parts: Vec<String> = passes.iter().map(|(id, ms)| format!("{id:?} {ms:.2}")).collect();
    eprintln!("issue 115 mesh timing: {label}: total {total:.2} ms ({})", parts.join(", "));
    total
}

#[test]
#[ignore = "measurement; prints GPU pass times"]
fn measure_fixed_cost_with_meshes() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = physical_context_or_skip("measure_fixed_cost_with_meshes") else { return };
    if !ctx.device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
        eprintln!("skipping measure_fixed_cost_with_meshes: no TIMESTAMP_QUERY");
        return;
    }
    let (world, camera) = valley();
    let reg = AssetRegistry::builtin_starter();
    let list = placements(&world);
    let meshes = reg.build_gpu_frame(&world, &list);
    eprintln!("issue 115 mesh timing: {} instances in {} cells", list.len(), world.cells.len());
    let base = RenderConfig {
        quality: RayQuality::Off,
        upscale_mode: UpscaleMode::TsrRcas,
        output_size: (1280, 720),
        max_render_height: 360,
        ..RenderConfig::default()
    };
    let phys = RenderConfig { shading: ShadingModel::Physical, ..base };
    let frames = 160;
    let styl_ms = report("stylised, rays off, 360 rows", &timed(&ctx, &world, camera, &reg, &meshes, base, frames));
    let full_ms = report("physical, default options", &timed(&ctx, &world, camera, &reg, &meshes, phys, frames));
    let perf_cfg = RenderConfig { physical: PhysicalOptions::performance(), ..phys };
    let perf_ms = report("physical, performance()", &timed(&ctx, &world, camera, &reg, &meshes, perf_cfg, frames));
    let frozen_cfg = RenderConfig {
        physical: PhysicalOptions { probe_cells_per_frame: 0, ..PhysicalOptions::performance() },
        ..phys
    };
    let frozen_ms = report(
        "physical, performance() without probe updates",
        &timed(&ctx, &world, camera, &reg, &meshes, frozen_cfg, frames),
    );
    eprintln!(
        "issue 115 mesh timing: physical overhead over stylised: default {:.2} ms, performance {:.2} ms, frozen {:.2} ms",
        full_ms - styl_ms,
        perf_ms - styl_ms,
        frozen_ms - styl_ms
    );
}
