//! CPU/GPU primary-ray parity with meshes and mismatch counts by kind (R70).

use manifold_assets::{
    AssetRegistry, CoordSpace, CpuMeshHit, GpuMeshInst, LARGE_MESH_TEX_SIZE, MESH_TEX_LARGE_BIT, MESH_TEX_SIZE,
    MeshAsset, MeshGpuFrame, MeshImportOptions, MeshNode, MeshTilt, PartBuilder, starter::MeshPlacement,
};
use manifold_core::builder::{Patch, WorldBuilder};
use manifold_core::consts::{CEIL, EYE, mat};
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{EdgeKind, LevelMeta, Pose, World};
use manifold_render::{
    BackendPreference, CpuPrimaryHit, GBufferSample, PARITY_DISTANCE_TOLERANCE, PARITY_MAX_STEPS, PARITY_RANGE,
    PHYSICAL_MAX_RAY_STEPS, PHYSICAL_PRIMARY_RANGE, ParityMeshes, ParityMismatchKind, ParityMismatches, RenderConfig,
    Renderer, ShadingModel, UpscaleMode, create_headless_context, gbuffer_shader_source, gbuffer_shader_source_for,
    mesh_parity_mismatch, trace_primary_with_mesh_layers, trace_primary_with_meshes,
};

fn box_asset(id: &str, half: f32, height: f32, color: [f32; 4]) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.add_box([-half, -half, 0.0], [half, half, height], color, 0.5, 0.0);
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish_full(
        id,
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        vec![],
        vec![],
        height,
    )
}

fn sphere_asset(id: &str, radius: f32, color: [f32; 4]) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.add_uv_sphere([0.0, 0.0, radius], radius, 8, 12, color, 0.4, 0.0);
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish_full(
        id,
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        vec![],
        vec![],
        radius * 2.0,
    )
}

fn quad_asset(id: &str, layer: u32, small: Vec<Vec<u8>>, large: Vec<Vec<u8>>, cutoff: f32) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.set_texture(layer);
    if cutoff > 0.0 {
        pb.set_alpha_cutoff(cutoff);
    }
    pb.add_quad_uv(
        [[0.0, 0.5, 0.0], [0.0, -0.5, 0.0], [0.0, -0.5, 1.0], [0.0, 0.5, 1.0]],
        [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
        [-1.0, 0.0, 0.0],
        [1.0; 4],
        0.6,
        0.0,
    );
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    let opts = MeshImportOptions::target_height(1.0).with_texture_size(if large.is_empty() {
        MESH_TEX_SIZE
    } else {
        LARGE_MESH_TEX_SIZE
    });
    MeshAsset::finish_full_with_options(
        id,
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        vec![],
        small,
        opts,
    )
    .with_large_textures(large)
}

/// 4x4 open-sky yard whose east doorway links with `flip: true` into a 3x3 lit room.
fn yard_and_mirrored_room() -> (World, Patch, Patch) {
    let mut b = WorldBuilder::new();
    let yard = b.euclidean_room(4, 4, 0.0, CEIL, mat::WHITE_TILE, mat::PLASTER, mat::SKY, true, 0);
    let room = b.euclidean_room(3, 3, 0.0, CEIL, mat::CONCRETE, mat::BRICK, mat::CEIL_TILE, false, 1);
    b.link_ex(yard.at(3, 1), 0, room.at(0, 1), 2, EdgeKind::Open, true, 0.0);
    let world = b.finish(LevelMeta {
        name: "r70 yard and mirrored room".into(),
        spawn: Pose::new(yard.at(0, 1), 0.35, 0.5, 0.0),
        ..LevelMeta::default()
    });
    (world, yard, room)
}

#[test]
fn parity_limits_match_the_shaders() {
    let src = gbuffer_shader_source();
    let step_decl = format!("const MAX_RAY_STEPS: i32 = {PARITY_MAX_STEPS};");
    assert!(src.contains(&step_decl), "gbuffer shader source missing `{step_decl}`");
    assert!(
        src.contains("let t_max = select(select(60.0, 160.0, PHYSICAL), env.ranges.x, env.ranges.x > 0.0);"),
        "gbuffer shader source missing physical/stylised t_max declaration"
    );
    assert_eq!(PARITY_RANGE, 60.0);

    let phys_src = gbuffer_shader_source_for(ShadingModel::Physical);
    let phys_step_decl = format!("const GBUFFER_PHYS_MAX_RAY_STEPS: u32 = {PHYSICAL_MAX_RAY_STEPS}u;");
    assert!(phys_src.contains(&phys_step_decl), "physical gbuffer shader source missing `{phys_step_decl}`");
    assert_eq!(PHYSICAL_PRIMARY_RANGE, 160.0);
}

#[test]
fn layers_variant_equals_the_old_twin_without_textures() {
    let mut b = WorldBuilder::new();
    let room = b.euclidean_room(4, 4, 0.0, CEIL, mat::CONCRETE, mat::BRICK, mat::CEIL_TILE, false, 1);
    let world = b.finish(LevelMeta { spawn: Pose::new(room.at(0, 1), 0.5, 0.5, 0.0), ..LevelMeta::default() });

    let mut reg = AssetRegistry::empty();
    reg.add_mesh(box_asset("box_a", 0.3, 0.8, [0.8, 0.3, 0.2, 1.0]), false).unwrap();
    reg.add_mesh(box_asset("box_b", 0.25, 1.1, [0.2, 0.6, 0.8, 1.0]), false).unwrap();
    let placements = [
        MeshPlacement { mesh_id: "box_a", pose: Pose::new(room.at(2, 1), 0.4, 0.5, 0.2), ..Default::default() },
        MeshPlacement { mesh_id: "box_b", pose: Pose::new(room.at(2, 2), 0.6, 0.4, 0.7), ..Default::default() },
    ];
    let frame = reg.build_gpu_frame(&world, &placements);
    let cam = Camera {
        cell: room.at(0, 1),
        pos: [0.5, 0.5, EYE],
        yaw: 0.15,
        pitch: -0.05,
        fov_y: 65.0_f32.to_radians(),
        ..Camera::default()
    };

    let mut mesh_hits = 0usize;
    for py in 0..20u32 {
        let ny = 1.0 - ((py as f32 + 0.5) / 20.0) * 2.0;
        for px in 0..20u32 {
            let nx = ((px as f32 + 0.5) / 20.0) * 2.0 - 1.0;
            let dir = cam.ray(nx, ny, 1.0);
            let old = trace_primary_with_meshes::<&[u8]>(&world, &frame, &[], cam.cell, cam.pos, dir, PARITY_RANGE);
            let new =
                trace_primary_with_mesh_layers::<&[u8]>(&world, &frame, &[], &[], cam.cell, cam.pos, dir, PARITY_RANGE);
            assert_eq!(new, old, "ray ({px}, {py}) differed");
            if new.surf == GBufferSample::SURF_MESH {
                mesh_hits += 1;
            }
        }
    }
    assert!(mesh_hits > 0, "expected test grid to hit placed boxes");
}

#[test]
fn large_layer_cut_out_is_seen_by_the_layers_twin() {
    let mut b = WorldBuilder::new();
    let room = b.euclidean_room(4, 3, 0.0, CEIL, mat::CONCRETE, mat::BRICK, mat::CEIL_TILE, false, 1);
    let world = b.finish(LevelMeta { spawn: Pose::new(room.at(0, 1), 0.5, 0.5, 0.0), ..LevelMeta::default() });

    let n = LARGE_MESH_TEX_SIZE as usize;
    let mut layer = vec![255u8; n * n * 4];
    for y in 0..n {
        for x in 0..n / 2 {
            layer[(y * n + x) * 4 + 3] = 0;
        }
    }
    let mut reg = AssetRegistry::empty();
    reg.add_mesh(quad_asset("large_card", MESH_TEX_LARGE_BIT, vec![], vec![layer], 0.5), false).unwrap();
    let placements =
        [
            MeshPlacement {
                mesh_id: "large_card",
                pose: Pose::new(room.at(2, 1), 0.5, 0.5, 0.0),
                ..Default::default()
            },
        ];
    let frame = reg.build_gpu_frame(&world, &placements);

    // Left half of the quad (u = 0.25 -> alpha 0): old twin ignores large textures and hits it;
    // the layers twin sees the cut-out and passes through to the wall behind.
    let transparent_hit_old = trace_primary_with_meshes::<&[u8]>(
        &world,
        &frame,
        &[],
        room.at(0, 1),
        [0.5, 0.75, 0.5],
        [1.0, 0.0, 0.0],
        PARITY_RANGE,
    );
    let transparent_hit_new = trace_primary_with_mesh_layers(
        &world,
        &frame,
        &[],
        &reg.large_mesh_textures,
        room.at(0, 1),
        [0.5, 0.75, 0.5],
        [1.0, 0.0, 0.0],
        PARITY_RANGE,
    );
    assert_eq!(transparent_hit_old.surf, GBufferSample::SURF_MESH);
    assert_ne!(transparent_hit_new.surf, GBufferSample::SURF_MESH);
    assert!(transparent_hit_new.t > transparent_hit_old.t);

    // Right half of the quad (u = 0.75 -> alpha 255): both twins hit the mesh.
    let opaque_hit_new = trace_primary_with_mesh_layers(
        &world,
        &frame,
        &[],
        &reg.large_mesh_textures,
        room.at(0, 1),
        [0.5, 0.25, 0.5],
        [1.0, 0.0, 0.0],
        PARITY_RANGE,
    );
    assert_eq!(opaque_hit_new.surf, GBufferSample::SURF_MESH);
}

fn sample_with(surf: u32, cell: u32, t: f32) -> GBufferSample {
    GBufferSample {
        pos: [0.5, 0.5, 0.5],
        t,
        cell,
        portal_steps: 0,
        surf,
        index: 0,
        part: 0,
        extra: 0,
        mirrored: false,
        normal: [0.0, 0.0, 1.0],
        motion: [0.0, 0.0],
    }
}

fn mesh_sample(cell: u32, t: f32, inst: u32, rel_tri: u32) -> GBufferSample {
    GBufferSample {
        surf: GBufferSample::SURF_MESH,
        index: inst & 0xFF,
        part: rel_tri & 0xFF,
        extra: ((inst >> 8) & 0xFF) | (((rel_tri >> 8) & 0x7FF) << 8),
        ..sample_with(GBufferSample::SURF_MESH, cell, t)
    }
}

fn cpu_hit(surf: u32, cell: u32, t: f32, mesh: Option<(u32, u32)>) -> CpuPrimaryHit {
    CpuPrimaryHit {
        surf,
        cell,
        t,
        portal_steps: 0,
        mesh: mesh.map(|(inst_idx, tri_idx)| CpuMeshHit {
            t,
            normal: [0.0, 0.0, 1.0],
            albedo: [1.0; 3],
            rough: 0.5,
            emissive: 0.0,
            inst_idx,
            tri_idx,
            bary: [0.25, 0.25],
        }),
        view_model: false,
    }
}

fn inst_with(cell: u32, mesh_id: u32, first_tri: u32) -> GpuMeshInst {
    GpuMeshInst {
        cell_aabb_min: [0.0; 3],
        cell,
        cell_aabb_max: [1.0; 3],
        bvh_root: 0,
        c2l_row0: [1.0, 0.0, 0.0, 0.0],
        c2l_row1: [0.0, 1.0, 0.0, 0.0],
        c2l_row2: [0.0, 0.0, 1.0, 0.0],
        meta: [mesh_id, 1, 0, first_tri],
        extra: [0; 4],
    }
}

#[test]
fn mismatch_rule_orders_kinds() {
    let empty = MeshGpuFrame::new();

    // Different surf -> Surface.
    assert_eq!(
        mesh_parity_mismatch(
            &cpu_hit(GBufferSample::SURF_WALL, 5, 2.0, None),
            &sample_with(GBufferSample::SURF_FLOOR, 5, 2.0),
            &[],
            &empty,
        ),
        Some(ParityMismatchKind::Surface)
    );

    // Same surf, 16-bit cell compare: 5 vs 5 + 65536 agrees; 5 vs 6 -> Cell.
    assert_eq!(
        mesh_parity_mismatch(
            &cpu_hit(GBufferSample::SURF_WALL, 5 + 65_536, 2.0, None),
            &sample_with(GBufferSample::SURF_WALL, 5, 2.0),
            &[],
            &empty,
        ),
        None
    );
    assert_eq!(
        mesh_parity_mismatch(
            &cpu_hit(GBufferSample::SURF_WALL, 5, 2.0, None),
            &sample_with(GBufferSample::SURF_WALL, 6, 2.0),
            &[],
            &empty,
        ),
        Some(ParityMismatchKind::Cell)
    );

    // Distance tolerance: 0.019 agrees, 0.021 -> Distance.
    assert_eq!(PARITY_DISTANCE_TOLERANCE, 0.02);
    assert_eq!(
        mesh_parity_mismatch(
            &cpu_hit(GBufferSample::SURF_WALL, 5, 2.0, None),
            &sample_with(GBufferSample::SURF_WALL, 5, 2.019),
            &[],
            &empty,
        ),
        None
    );
    assert_eq!(
        mesh_parity_mismatch(
            &cpu_hit(GBufferSample::SURF_WALL, 5, 2.0, None),
            &sample_with(GBufferSample::SURF_WALL, 5, 2.021),
            &[],
            &empty,
        ),
        Some(ParityMismatchKind::Distance)
    );

    // Two misses agree regardless of cell and t.
    assert_eq!(
        mesh_parity_mismatch(
            &cpu_hit(GBufferSample::SURF_MISS, 9, 37.0, None),
            &sample_with(GBufferSample::SURF_MISS, 5, 60.0),
            &[],
            &empty,
        ),
        None
    );

    // Mesh hits: byte-equal instance record & matching absolute triangle agree; different record -> Instance;
    // rel_tri + meta[3] one off -> Triangle.
    let mut frame = MeshGpuFrame::new();
    let rec_a = inst_with(5, 1, 100);
    let rec_b = inst_with(5, 2, 100);
    frame.instances.push(rec_a);
    frame.instances.push(rec_b);
    let gpu_insts = [rec_b, rec_a];

    assert_eq!(
        mesh_parity_mismatch(
            &cpu_hit(GBufferSample::SURF_MESH, 5, 3.0, Some((0, 107))),
            &mesh_sample(5, 3.0, 1, 7),
            &gpu_insts,
            &frame,
        ),
        None
    );
    assert_eq!(
        mesh_parity_mismatch(
            &cpu_hit(GBufferSample::SURF_MESH, 5, 3.0, Some((0, 107))),
            &mesh_sample(5, 3.0, 0, 7),
            &gpu_insts,
            &frame,
        ),
        Some(ParityMismatchKind::Instance)
    );
    assert_eq!(
        mesh_parity_mismatch(
            &cpu_hit(GBufferSample::SURF_MESH, 5, 3.0, Some((0, 108))),
            &mesh_sample(5, 3.0, 1, 7),
            &gpu_insts,
            &frame,
        ),
        Some(ParityMismatchKind::Triangle)
    );

    // Out-of-range GPU/CPU instance indices and u32::MAX meta[3] never panic or overflow.
    assert_eq!(
        mesh_parity_mismatch(
            &cpu_hit(GBufferSample::SURF_MESH, 5, 3.0, Some((0, 107))),
            &mesh_sample(5, 3.0, 99, 7),
            &gpu_insts,
            &frame,
        ),
        Some(ParityMismatchKind::Instance)
    );
    assert_eq!(
        mesh_parity_mismatch(
            &cpu_hit(GBufferSample::SURF_MESH, 5, 3.0, Some((99, 107))),
            &mesh_sample(5, 3.0, 1, 7),
            &gpu_insts,
            &frame,
        ),
        Some(ParityMismatchKind::Instance)
    );
    let rec_max = inst_with(5, 3, u32::MAX);
    frame.instances.push(rec_max);
    assert_eq!(
        mesh_parity_mismatch(
            &cpu_hit(GBufferSample::SURF_MESH, 5, 3.0, Some((2, 0))),
            &mesh_sample(5, 3.0, 0, 1),
            &[rec_max],
            &frame,
        ),
        Some(ParityMismatchKind::Triangle)
    );

    // ParityMismatches::add and total().
    let mut m = ParityMismatches::default();
    m.add(ParityMismatchKind::Surface, true);
    m.add(ParityMismatchKind::Surface, false);
    m.add(ParityMismatchKind::Cell, true);
    m.add(ParityMismatchKind::Distance, false);
    m.add(ParityMismatchKind::Instance, false);
    m.add(ParityMismatchKind::Triangle, false);
    assert_eq!(m.surface, 2);
    assert_eq!(m.gpu_miss, 1);
    assert_eq!(m.cell, 1);
    assert_eq!(m.distance, 1);
    assert_eq!(m.instance, 1);
    assert_eq!(m.triangle, 1);
    assert_eq!(m.total(), 6);
}

#[test]
fn mesh_parity_agrees_in_plain_and_mirrored_charts() {
    let ctx = match create_headless_context(BackendPreference::Auto) {
        Ok(ctx) => ctx,
        Err(e) => {
            manifold_render::test_support::gpu_unavailable("mesh_parity_agrees_in_plain_and_mirrored_charts", &e);
            return;
        }
    };

    let (world, yard, room) = yard_and_mirrored_room();
    let mut reg = AssetRegistry::empty();
    reg.add_mesh(box_asset("crate_box", 0.25, 0.75, [0.82, 0.35, 0.22, 1.0]), false).unwrap();
    reg.add_mesh(sphere_asset("orb", 0.28, [0.22, 0.62, 0.88, 1.0]), false).unwrap();
    reg.add_mesh(box_asset("vm_gun", 0.04, 0.08, [0.3, 0.32, 0.36, 1.0]), false).unwrap();

    // 256x256 alpha checkerboard (32x32 squares) for an alpha-cut card.
    let side = MESH_TEX_SIZE as usize;
    let mut checker = Vec::with_capacity(side * side * 4);
    for y in 0..side {
        for x in 0..side {
            let opaque = ((x / 32) + (y / 32)).is_multiple_of(2);
            checker.extend_from_slice(&[220, 200, 140, if opaque { 255 } else { 0 }]);
        }
    }
    reg.add_mesh(quad_asset("cut_card", 0, vec![checker], vec![], 0.5), false).unwrap();

    let cam = Camera {
        cell: yard.at(0, 1),
        pos: [0.35, 0.5, EYE],
        yaw: 0.0,
        pitch: -0.05,
        fov_y: 65.0_f32.to_radians(),
        ..Camera::default()
    };
    let (fwd, right, up) = cam.basis();
    let vm_pos = [0, 1, 2].map(|k| cam.pos[k] + fwd[k] * 0.28 + right[k] * 0.14 - up[k] * 0.12);

    let placements = [
        // Yard box straddling a cell edge (creates portal copies).
        MeshPlacement { mesh_id: "crate_box", pose: Pose::new(yard.at(1, 2), 0.95, 0.25, 0.3), ..Default::default() },
        // Yard sphere to the right of the view.
        MeshPlacement { mesh_id: "orb", pose: Pose::new(yard.at(2, 0), 0.35, 0.72, 0.0), ..Default::default() },
        // Alpha-cut card in the yard, slightly off the doorway centreline so the mirrored room shows through.
        MeshPlacement { mesh_id: "cut_card", pose: Pose::new(yard.at(1, 1), 0.8, 0.85, 0.15), ..Default::default() },
        // Box and sphere inside the mirrored room, visible straight through the mirrored doorway.
        MeshPlacement { mesh_id: "crate_box", pose: Pose::new(room.at(0, 1), 0.55, 0.35, 0.2), ..Default::default() },
        MeshPlacement { mesh_id: "orb", pose: Pose::new(room.at(1, 1), 0.35, 0.65, 0.0), ..Default::default() },
        // First-person view model.
        MeshPlacement {
            mesh_id: "vm_gun",
            pose: Pose { cell: cam.cell, x: vm_pos[0], y: vm_pos[1], yaw: cam.yaw, mirror: cam.mirror },
            z_offset: vm_pos[2],
            tilt: MeshTilt::new(cam.pitch, cam.roll),
            view_model: true,
            ..Default::default()
        },
    ];
    let frame = reg.build_gpu_frame(&world, &placements);

    let cfg = RenderConfig { output_size: (320, 180), upscale_mode: UpscaleMode::Bilinear, ..RenderConfig::default() };
    let mut renderer = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, cfg);
    renderer.upload_cells(&ctx.device, &ctx.queue, &pack_cells(&world, &LightBake::flat(world.len(), 0.6)));
    renderer.upload_mesh_textures(&ctx.device, &ctx.queue, &reg.mesh_textures);
    let _ = renderer.upload_large_mesh_textures(&ctx.device, &ctx.queue, &reg.large_mesh_textures);

    let meshes = ParityMeshes { frame: &frame, textures: &reg.mesh_textures, large_textures: &reg.large_mesh_textures };
    let rep = renderer.check_cpu_gpu_parity_with_meshes(&ctx.device, &ctx.queue, &world, cam, &meshes, PARITY_RANGE);
    let m = rep.mismatches;
    println!(
        "r70_mesh_parity: {}/{} ({:.2}%), mismatches: surface={} (gpu_miss={}) cell={} distance={} instance={} triangle={}",
        rep.matching_pixels,
        rep.total_pixels,
        rep.agreement_ratio * 100.0,
        m.surface,
        m.gpu_miss,
        m.cell,
        m.distance,
        m.instance,
        m.triangle
    );

    assert!(rep.agreement_ratio >= 0.995, "agreement {:.4} < 0.995 ({m:?})", rep.agreement_ratio);
    assert_eq!(m.total(), rep.total_pixels - rep.matching_pixels);

    let g = renderer.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer readback");
    let mesh_pixels = g.samples.iter().filter(|s| s.surf == GBufferSample::SURF_MESH).count();
    let mirrored_mesh_pixels = g
        .samples
        .iter()
        .filter(|s| s.surf == GBufferSample::SURF_MESH && (room.contains(s.cell) || s.mirrored))
        .count();
    assert!(mesh_pixels >= 2_000, "expected >= 2000 SURF_MESH pixels, got {mesh_pixels}");
    assert!(mirrored_mesh_pixels >= 200, "expected >= 200 mirrored SURF_MESH pixels, got {mirrored_mesh_pixels}");
}

#[test]
fn old_check_reports_kinds_and_keeps_its_ratio() {
    let ctx = match create_headless_context(BackendPreference::Auto) {
        Ok(ctx) => ctx,
        Err(e) => {
            manifold_render::test_support::gpu_unavailable("old_check_reports_kinds_and_keeps_its_ratio", &e);
            return;
        }
    };

    let (world, yard, _room) = yard_and_mirrored_room();
    let cam = Camera {
        cell: yard.at(0, 1),
        pos: [0.35, 0.5, EYE],
        yaw: 0.0,
        pitch: -0.05,
        fov_y: 65.0_f32.to_radians(),
        ..Camera::default()
    };

    let cfg = RenderConfig { output_size: (320, 180), upscale_mode: UpscaleMode::Bilinear, ..RenderConfig::default() };
    let mut renderer = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, cfg);
    renderer.upload_cells(&ctx.device, &ctx.queue, &pack_cells(&world, &LightBake::flat(world.len(), 0.6)));

    let rep = renderer.check_cpu_gpu_parity(&ctx.device, &ctx.queue, &world, cam);
    let disagree = rep.total_pixels - rep.matching_pixels;
    assert!(
        disagree <= rep.total_pixels / 5000,
        "mesh-less parity had {disagree}/{} mismatches ({:?})",
        rep.total_pixels,
        rep.mismatches
    );
    assert_eq!(rep.mismatches.total(), disagree);
    assert_eq!(rep.mismatches.surface, 0);
}
