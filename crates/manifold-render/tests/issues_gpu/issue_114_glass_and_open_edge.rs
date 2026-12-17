//! Issue 114 follow-up: glass that traces no reflection ray (physical `RayQuality::Low`) also
//! reflects the sky under open sky, Fresnel-weighted, and cells flagged `OPEN_BOUNDARY` count as
//! open sky for the term, as they do for the sun's runout.

use crate::issue_113_scene::{Scene, config, default_sky, floor_pixels, luma, mean_over, scene};
use manifold_assets::math::linear_to_srgb;
use manifold_assets::{
    CoordSpace, MeshAsset, MeshImportOptions, MeshMaterial, MeshNode, MeshPlacement, NO_MESH_TEX, PartBuilder,
};
use manifold_core::consts::flag;
use manifold_core::gpu::pack_cells;
use manifold_core::view::Camera;
use manifold_core::world::Pose;
use manifold_light::{BakeConfig, bake};
use manifold_render::test_support::{LightTargets, physical_context_or_skip, read_light_targets, renderer_for};
use manifold_render::{FrameScene, GBufferSample, GpuContext, PhysicalOptions, RayQuality, RenderConfig};

const PANE: &str = "issue114_pane";

/// A horizontal thin glass pane 0.9 cells square, facing up (a table top, a skylight seen from
/// above, a sheet of still water).
fn pane() -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.set_texture(NO_MESH_TEX);
    let w = linear_to_srgb(1.0);
    let h = 0.45;
    pb.add_quad([[-h, -h, 0.0], [h, -h, 0.0], [h, h, 0.0], [-h, h, 0.0]], [0.0, 0.0, 1.0], [w, w, w, 1.0], 0.02, 0.0);
    let mut part = pb.finish();
    part.surface.material = 1;
    let glass = MeshMaterial {
        roughness: 0.02,
        metallic: 0.0,
        double_sided: true,
        transmission: 0.9,
        ior: 1.5,
        ..MeshMaterial::default()
    };
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish_full_with_options(
        PANE,
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![part],
        Vec::new(),
        Vec::new(),
        MeshImportOptions::scale(1.0).keep_origin(),
    )
    .with_materials(vec![glass])
}

fn sky_term(on: bool) -> PhysicalOptions {
    PhysicalOptions { sky_reflection: Some(on), ..PhysicalOptions::default() }
}

fn glass_scene() -> Scene {
    let mut s = scene(default_sky());
    s.registry.add_mesh(pane(), false).expect("pane");
    s
}

fn panes(cells: &[u32]) -> Vec<MeshPlacement<'static>> {
    cells
        .iter()
        .map(|&c| MeshPlacement {
            mesh_id: PANE,
            pose: Pose::new(c, 0.5, 0.5, 0.0),
            z_offset: 0.3,
            ..Default::default()
        })
        .collect()
}

fn render(
    ctx: &GpuContext,
    s: &Scene,
    cfg: RenderConfig,
    camera: Camera,
    placements: &[MeshPlacement<'_>],
    frames: u32,
) -> (LightTargets, Vec<GBufferSample>) {
    let mut r = renderer_for(ctx, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &s.cells);
    r.upload_material_overrides(&ctx.device, &ctx.queue, &s.registry);
    r.upload_mesh_assets(&ctx.device, &ctx.queue, &s.registry);
    let meshes = s.registry.build_gpu_frame(&s.world, placements);
    for i in 0..frames {
        let scene = FrameScene { meshes: Some(&meshes), ..s.frame(camera, i == 0) };
        let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
    }
    let lt = read_light_targets(ctx, &r);
    let g = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer").samples;
    (lt, g)
}

fn bits_equal(a: &[[f32; 4]], b: &[[f32; 4]]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.map(f32::to_bits) == y.map(f32::to_bits))
}

fn mesh_pixels(g: &[GBufferSample], keep: impl Fn(u32) -> bool) -> Vec<usize> {
    g.iter().enumerate().filter(|(_, p)| p.surf == GBufferSample::SURF_MESH && keep(p.cell)).map(|(i, _)| i).collect()
}

#[test]
fn glass_under_open_sky_reflects_the_sky_at_low() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = physical_context_or_skip("glass_under_open_sky_reflects_the_sky_at_low") else { return };
    let s = glass_scene();
    // Panes over the smooth yard columns in front of the camera.
    let yard_panes = panes(&[s.yard_at(1, 2), s.yard_at(2, 2), s.yard_at(1, 3), s.yard_at(2, 3)]);
    let (off, g) = render(&ctx, &s, config(RayQuality::Low, sky_term(false)), s.yard_camera, &yard_panes, 16);
    let (on, _) = render(&ctx, &s, config(RayQuality::Low, sky_term(true)), s.yard_camera, &yard_panes, 16);
    let glass = mesh_pixels(&g, |c| s.is_yard(c));
    assert!(glass.len() > 300, "glass pixels: {}", glass.len());

    // Low traces no reflection ray; the term puts the sky's reflection into the glass's
    // reflection, on top of what it transmits.
    assert!(on.spec.iter().all(|p| p[3] < 0.0), "Low traces no reflection ray");
    let changed = glass.iter().filter(|&&i| on.spec[i].map(f32::to_bits) != off.spec[i].map(f32::to_bits)).count();
    assert!(changed > glass.len() * 9 / 10, "{changed} of {} glass pixels changed", glass.len());
    let (l_off, l_on) = (mean_over(&off.spec, &glass, luma), mean_over(&on.spec, &glass, luma));
    let blue = |t: &[[f32; 4]]| mean_over(t, &glass, |p| p[2]) / mean_over(t, &glass, |p| p[0]).max(1.0e-9);
    eprintln!(
        "issue 114: glass specular luminance {l_off} -> {l_on}, blue/red {} -> {}",
        blue(&off.spec),
        blue(&on.spec)
    );
    // Without the term, glass that traces no reflection ray already reflects the probes' light
    // along its mirror direction (issue 157). The term moves that reflection toward the sky map,
    // as it does on opaque surfaces, instead of adding the sky on top of it (the probes already
    // hold the sky's light): the glass gets brighter and bluer on average, while a channel the
    // probes hold more of than the sky (red, from the sunlit yard) may drop on single pixels.
    assert!(l_on > l_off * 1.02, "the glass reflects the sky: {l_off} -> {l_on}");
    assert!(blue(&on.spec) > blue(&off.spec), "the reflection is the blue sky's");
    // Nothing but the glass's (and the smooth floor's) specular moved.
    assert!(bits_equal(&on.diff, &off.diff), "the sky term changes specular only");

    // With reflection rays (High) glass traces its reflection and the term is never used.
    let (h_off, _) = render(&ctx, &s, config(RayQuality::High, sky_term(false)), s.yard_camera, &yard_panes, 6);
    let (h_on, _) = render(&ctx, &s, config(RayQuality::High, sky_term(true)), s.yard_camera, &yard_panes, 6);
    assert!(bits_equal(&h_on.spec, &h_off.spec), "High changed");
}

#[test]
fn roofed_glass_is_unchanged() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = physical_context_or_skip("roofed_glass_is_unchanged") else { return };
    let s = glass_scene();
    let room_panes = panes(&[s.room_base + 3 + 1, s.room_base + 6 + 1]);
    let (off, g) = render(&ctx, &s, config(RayQuality::Low, sky_term(false)), s.room_camera, &room_panes, 12);
    let (on, _) = render(&ctx, &s, config(RayQuality::Low, sky_term(true)), s.room_camera, &room_panes, 12);
    let glass = mesh_pixels(&g, |c| !s.is_yard(c));
    assert!(glass.len() > 300, "glass pixels: {}", glass.len());
    assert!(bits_equal(&on.spec, &off.spec) && bits_equal(&on.diff, &off.diff), "roofed glass changed");
}

#[test]
fn open_boundary_cells_count_as_open_sky() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = physical_context_or_skip("open_boundary_cells_count_as_open_sky") else { return };
    // The roofed room's cells flagged `OPEN_BOUNDARY` by hand: the sun's runout already treats
    // them as open sky, and so does the sky reflection now.
    let mut s = scene(default_sky());
    let room: Vec<u32> = (s.room_base..s.room_base + 9).collect();
    for &c in &room {
        s.world.cells[c as usize].flags |= flag::OPEN_BOUNDARY;
    }
    s.cells = pack_cells(&s.world, &bake(&s.world, &BakeConfig::default()));
    let (off, g) = render(&ctx, &s, config(RayQuality::Low, sky_term(false)), s.room_camera, &[], 24);
    let (on, _) = render(&ctx, &s, config(RayQuality::Low, sky_term(true)), s.room_camera, &[], 24);
    let floor = floor_pixels(&g, |c| room.contains(&c));
    assert!(floor.len() > 500, "room floor pixels: {}", floor.len());
    let changed = floor.iter().filter(|&&i| on.spec[i].map(f32::to_bits) != off.spec[i].map(f32::to_bits)).count();
    eprintln!("issue 114: {changed} of {} flagged room floor pixels take the sky term", floor.len());
    assert!(changed > floor.len() / 2, "{changed} of {} flagged floor pixels changed", floor.len());
}
