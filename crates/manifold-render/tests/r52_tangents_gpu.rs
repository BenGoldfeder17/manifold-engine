//! R52 GPU tests: interpolated vertex tangents from glTF `TANGENT` and MikkTSpace generation,
//! decimated sphere vs smooth sphere reference, orientation tile directly / on a mirrored
//! instance / through a mirrored portal (both horizontal and vertical light directions), and
//! high-angle negative-handedness bit-pattern round-trip on the GPU.

use manifold_assets::math::{oct_decode_snorm16, oct_encode_snorm16};
use manifold_assets::mesh_material::MeshMaterial;
use manifold_assets::realism_kit::gltf_writer::write_glb;
use manifold_assets::realism_kit::spheres::{decimated_sphere, smooth_sphere};
use manifold_assets::realism_kit::{KitGroup, KitOptions, KitProfile, MemorySink, generate_into};
use manifold_assets::starter::MeshPlacement;
use manifold_assets::{
    AssetRegistry, CoordSpace, MESH_TEX_SIZE, MeshAsset, MeshImportOptions, MeshNode, NO_MESH_TEX, PartBuilder,
    TANGENT_PRESENT_BIT, TextureSize, decode_tangent_angle, load_gltf_bytes_with_options,
};
use manifold_core::WorldBuilder;
use manifold_core::consts::{CEIL, mat};
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{EdgeKind, GeometryMode, LevelMeta, Pose, SkySettings, World};
use manifold_render::test_support::{
    manual_exposure, mean_luminance, physical_context_or_skip, read_resolved_linear, render_frames, renderer_for,
};
use manifold_render::{
    DEFAULT_PHYSICAL_EV100, DynamicLightInput, FrameScene, GpuContext, RayQuality, RenderConfig, ShadingModel,
    UpscaleMode,
};

const W: u32 = 320;
const H: u32 = 180;
const FOV_Y_DEG: f32 = 50.0;

fn closed_room_world() -> (World, u32, u32) {
    let mut b = WorldBuilder::new();
    let room = b.euclidean_room(3, 3, 0.0, CEIL, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, false, 0);
    let cam_cell = room.at(0, 1);
    let target_cell = room.at(1, 1);
    let world = b.finish(LevelMeta {
        sky: SkySettings { enabled: false, ..SkySettings::default() },
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    (world, cam_cell, target_cell)
}

fn mirrored_portal_world() -> (World, u32, u32) {
    let mut b = WorldBuilder::new();
    let room_a = b.euclidean_room(1, 1, 0.0, CEIL, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, false, 0);
    let room_b = b.euclidean_room(1, 1, 0.0, CEIL, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, false, 0);
    // +X edge (0) of room_a linked to -X edge (2) of room_b with flip = true.
    b.link_ex(room_a.at(0, 0), 0, room_b.at(0, 0), 2, EdgeKind::Open, true, 0.0);
    let world = b.finish(LevelMeta {
        geometry_mode: GeometryMode::NonEuclidean,
        sky: SkySettings { enabled: false, ..SkySettings::default() },
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    (world, room_a.at(0, 0), room_b.at(0, 0))
}

fn point_light(cell: u32, pos: [f32; 3], intensity: f32) -> DynamicLightInput {
    // Tangent-frame tests place grazing probe lights outside the 1x1/2x1 room walls (`y < 0` or
    // `y > 1`) and test normal interpolation rather than wall shadow occlusion.
    DynamicLightInput {
        cell,
        pos,
        color: [1.0, 1.0, 1.0],
        intensity,
        radius: 6.0,
        casts_shadow: false,
        ..DynamicLightInput::default()
    }
}

fn render_physical(
    ctx: &GpuContext,
    world: &World,
    reg: &AssetRegistry,
    placements: &[MeshPlacement<'_>],
    camera: Camera,
    lights: &[DynamicLightInput],
) -> (Vec<[f32; 4]>, u32, u32) {
    let frame = reg.build_gpu_frame(world, placements);
    let cfg = RenderConfig {
        shading: ShadingModel::Physical,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (W, H),
        quality: RayQuality::Low,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(ctx, cfg);
    r.set_probe_updates(false);
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(world, &LightBake::flat(world.len(), 0.0)));
    r.upload_mesh_assets(&ctx.device, &ctx.queue, reg);
    let post = manual_exposure(DEFAULT_PHYSICAL_EV100);
    let _ = render_frames(ctx, &mut r, 1, |reset| FrameScene {
        world: Some(world),
        camera,
        meshes: Some(&frame),
        dynamic_lights: lights,
        sky: world.meta.sky,
        fog_density: 0.0,
        post,
        reset_history: reset,
        ..FrameScene::default()
    });
    let resolved = read_resolved_linear(ctx, &r);
    let (rw, rh) = r.render_size();
    (resolved, rw, rh)
}

fn luma(px: [f32; 4]) -> f32 {
    0.2126 * px[0] + 0.7152 * px[1] + 0.0722 * px[2]
}

fn patch_luma(img: &[[f32; 4]], w: u32, h: u32, cx: u32, cy: u32, half: u32) -> f32 {
    let x0 = cx.saturating_sub(half);
    let x1 = (cx + half).min(w);
    let y0 = cy.saturating_sub(half);
    let y1 = (cy + half).min(h);
    let mut sum = 0.0_f64;
    let mut n = 0usize;
    for y in y0..y1 {
        for x in x0..x1 {
            sum += f64::from(luma(img[(y * w + x) as usize]));
            n += 1;
        }
    }
    if n == 0 { 0.0 } else { (sum / n as f64) as f32 }
}

/// R52 test 1: decimated sphere with baked normal map (both with glTF `TANGENT` and without
/// `TANGENT`, using generated MikkTSpace tangents) matches the smooth 128x64 reference sphere in
/// physical shading.
#[test]
fn decimated_sphere_matches_smooth_sphere_in_physical_mode() {
    let Some(ctx) = physical_context_or_skip("decimated_sphere_matches_smooth_sphere_in_physical_mode") else {
        return;
    };

    let (dec_with_scene, _) = decimated_sphere(KitProfile::Full, true).expect("decimated sphere with tangents");
    let (dec_no_scene, _) = decimated_sphere(KitProfile::Full, false).expect("decimated sphere without tangents");
    let smooth_scene = smooth_sphere();

    let opts = MeshImportOptions::real_scale().keep_origin().with_texture_size(TextureSize::S1024);
    let m_with = load_gltf_bytes_with_options("dec_with", &write_glb(&dec_with_scene).unwrap(), &opts).unwrap();
    let m_no = load_gltf_bytes_with_options("dec_no", &write_glb(&dec_no_scene).unwrap(), &opts).unwrap();
    let m_smooth = load_gltf_bytes_with_options("smooth", &write_glb(&smooth_scene).unwrap(), &opts).unwrap();

    // Every triangle of both decimated spheres must carry packed vertex tangents in uv2.w.
    assert!(m_with.rest_bvh.tris.iter().all(|t| (t.uv2[3].to_bits() & TANGENT_PRESENT_BIT) != 0));
    assert!(m_no.rest_bvh.tris.iter().all(|t| (t.uv2[3].to_bits() & TANGENT_PRESENT_BIT) != 0));

    // Also build a flat-shaded baseline with its normal map stripped, to prove the normal map +
    // vertex tangents actually eliminate the faceting.
    let mut m_flat = m_with.clone();
    m_flat.id = "dec_flat".into();
    for mat in &mut m_flat.materials {
        mat.normal_layer = NO_MESH_TEX;
    }

    let mut reg = AssetRegistry::empty();
    reg.add_mesh(m_with, false).unwrap();
    reg.add_mesh(m_no, false).unwrap();
    reg.add_mesh(m_smooth, false).unwrap();
    reg.add_mesh(m_flat, false).unwrap();

    let (world, cam_cell, cell) = closed_room_world();
    // Sphere radius = 0.5 m = 0.25 cells, centered at z = 0.25 cells above z_offset.
    // Camera sits in `cam_cell` at x = 0.65 (0.85 cells from the sphere center at cell x = 0.5).
    let sphere_z = 0.45;
    let center_z = sphere_z + 0.25;
    let cam = Camera {
        cell: cam_cell,
        pos: [0.65, 0.5, center_z],
        yaw: 0.0,
        pitch: 0.0,
        fov_y: FOV_Y_DEG.to_radians(),
        ..Camera::default()
    };
    // Move the light far enough away (1.5 cells) so chord depth differences (~0.019 cells) on the
    // 16x8 sphere do not create artificial 1/d^2 point-light distance error vs the 128x64 sphere.
    let light = point_light(cell, [-0.55, 0.5 + 1.10, center_z + 0.70], 18.0);

    let render_sphere = |id: &str| {
        let p = MeshPlacement {
            mesh_id: id,
            pose: Pose::new(cell, 0.5, 0.5, 0.0),
            z_offset: sphere_z,
            scale: 1.0,
            ..Default::default()
        };
        render_physical(&ctx, &world, &reg, &[p], cam, &[light])
    };

    let (img_smooth, rw, rh) = render_sphere("smooth");
    let (img_with, _, _) = render_sphere("dec_with");
    let (img_no, _, _) = render_sphere("dec_no");
    let (img_flat, _, _) = render_sphere("dec_flat");

    // Compare interior disc of the sphere (well inside silhouette so silhouette polygonization does
    // not dominate shading error).
    let cx = rw as f32 * 0.5;
    let cy = rh as f32 * 0.5;
    let disc_r = (rh as f32) * 0.22;

    let compare = |a: &[[f32; 4]], b: &[[f32; 4]]| -> (f64, f64) {
        let mut sq_err = 0.0_f64;
        let mut ref_sq = 0.0_f64;
        let mut max_abs = 0.0_f64;
        let mut count = 0usize;
        for y in 0..rh {
            for x in 0..rw {
                let dx = x as f32 + 0.5 - cx;
                let dy = y as f32 + 0.5 - cy;
                if dx * dx + dy * dy <= disc_r * disc_r {
                    let la = f64::from(luma(a[(y * rw + x) as usize]));
                    let lb = f64::from(luma(b[(y * rw + x) as usize]));
                    let d = (la - lb).abs();
                    sq_err += d * d;
                    ref_sq += la * la;
                    max_abs = max_abs.max(d);
                    count += 1;
                }
            }
        }
        assert!(count > 100, "interior sphere disc too small ({count} px)");
        let rel_rms = (sq_err / ref_sq.max(1.0e-12)).sqrt();
        (rel_rms, max_abs)
    };

    let (rms_with, _) = compare(&img_smooth, &img_with);
    let (rms_no, _) = compare(&img_smooth, &img_no);
    let (rms_flat, _) = compare(&img_smooth, &img_flat);
    let (rms_with_vs_no, _) = compare(&img_with, &img_no);

    assert!(
        rms_with < 0.06,
        "decimated sphere (authored TANGENT) vs smooth rel RMS = {rms_with:.4} (expected < 0.06; flat = {rms_flat:.4})"
    );
    assert!(
        rms_no < 0.06,
        "decimated sphere (MikkTSpace) vs smooth rel RMS = {rms_no:.4} (expected < 0.06; flat = {rms_flat:.4})"
    );
    assert!(
        rms_with * 2.0 < rms_flat && rms_no * 2.0 < rms_flat,
        "normal-mapped decimated spheres ({rms_with:.4}, {rms_no:.4}) must be >2x closer to smooth than flat ({rms_flat:.4})"
    );
    assert!(
        rms_with_vs_no < 0.02,
        "authored vs MikkTSpace decimated spheres differed by rel RMS {rms_with_vs_no:.4} (expected < 0.02)"
    );
}

/// R52 test 2: normal-map orientation tile (both plain `w = +1` and UV-mirrored `w = -1` halves)
/// shaded directly, on a mirrored instance, and through a mirrored portal under left lighting and
/// top lighting.
#[test]
fn orientation_tile_matches_light_direction_direct_mirrored_instance_and_mirrored_portal() {
    let Some(ctx) = physical_context_or_skip(
        "orientation_tile_matches_light_direction_direct_mirrored_instance_and_mirrored_portal",
    ) else {
        return;
    };

    let mut sink = MemorySink::default();
    let kit_opts = KitOptions { seed: 1, profile: KitProfile::Full, groups: vec![KitGroup::Calibration] };
    generate_into(&kit_opts, &mut sink).expect("generate calibration kit");
    let tile_glb = sink.files.get("meshes/kit_orientation_tile_wall.glb").expect("wall orientation tile glb");

    // `kit_orientation_tile_wall`: faces +X in kit space (local x = 0, y in [-0.5, +0.5] cells,
    // z in [0, 0.5] cells). Plain half is y in [-0.5, 0] (w = +1), UV-mirrored half is y in [0, +0.5]
    // (w = -1). Placed with yaw = PI so it faces -X toward the camera looking +X!
    // With yaw = PI (unmirrored):
    //   local +Y -> cell -Y (screen right!)
    //   local -Y -> cell +Y (screen left!)
    //   local +Z -> cell +Z (screen up!)
    // So:
    //   - plain half (local y < 0) sits on screen LEFT (cell y > 0.5)
    //   - UV-mirrored half (local y > 0) sits on screen RIGHT (cell y < 0.5)
    //   - With pose.mirror = true and yaw = PI: local +Y flips to cell +Y (screen left!), swapping
    //     which half sits on left vs right while keeping BOTH halves' domes convex and lit from the
    //     world light side!
    let import_opts = MeshImportOptions::real_scale().keep_origin().with_texture_size(TextureSize::S1024);
    let tile_mesh = load_gltf_bytes_with_options("wall_tile", tile_glb, &import_opts).expect("import wall tile");
    assert!(tile_mesh.rest_bvh.tris.iter().all(|t| (t.uv2[3].to_bits() & TANGENT_PRESENT_BIT) != 0));
    let mut reg = AssetRegistry::empty();
    reg.add_mesh(tile_mesh, false).unwrap();

    // Helper: on the rendered tile spanning horizontally across the screen center, measure the
    // center dome of the left half (screen x ~ 0.35*W) and the center dome of the right half
    // (screen x ~ 0.65*W). Each dome has radius ~0.12 of half-width.
    let assert_dome_gradient = |img: &[[f32; 4]],
                                rw: u32,
                                rh: u32,
                                label: &str,
                                expect_left_brighter: bool,
                                expect_top_brighter: Option<bool>| {
        let cy = rh / 2;
        // Project dome centers accurately from camera distance and tile geometry:
        // Tile width = 1.0 cell (2 sub-tiles of 0.5 cell each), height = 0.5 cell.
        // Center dome of each sub-tile is at ±0.25 cell from center horizontally, z = mid_z.
        // At distance d = 0.90 cells, fov_y = 50 deg, half_h = d * tan(25 deg) = 0.4197 cells,
        // half_w = half_h * (rw / rh) = 0.746 cells.
        // So ±0.25 cells projects to ±(0.25 / 0.746) * (rw/2) = ±0.1675 * rw from screen center!
        // Dome footprint radius = 0.12 * 0.5 = 0.06 cells -> ~0.040 * rw (~13 px at 320 wide);
        // sample at ±6 px from each dome center!
        let dx_dome = ((rw as f32) * 0.1675).round() as u32;
        let off = ((rw as f32) * 0.020).round().max(3.0) as u32;
        let half = 2u32;

        for (side_name, dome_x) in [("left_half_dome", rw / 2 - dx_dome), ("right_half_dome", rw / 2 + dx_dome)] {
            if let Some(top_brighter) = expect_top_brighter {
                let top_l = patch_luma(img, rw, rh, dome_x, cy - off, half);
                let bot_l = patch_luma(img, rw, rh, dome_x, cy + off, half);
                if top_brighter {
                    assert!(
                        top_l > bot_l * 1.15,
                        "{label} {side_name}: expected top ({top_l:.4}) > bottom ({bot_l:.4}) by >= 15%"
                    );
                } else {
                    assert!(
                        bot_l > top_l * 1.15,
                        "{label} {side_name}: expected bottom ({bot_l:.4}) > top ({top_l:.4}) by >= 15%"
                    );
                }
            } else {
                let left_l = patch_luma(img, rw, rh, dome_x - off, cy, half);
                let right_l = patch_luma(img, rw, rh, dome_x + off, cy, half);
                if expect_left_brighter {
                    assert!(
                        left_l > right_l * 1.15,
                        "{label} {side_name}: expected screen-left ({left_l:.4}) > screen-right ({right_l:.4}) by >= 15%"
                    );
                } else {
                    assert!(
                        right_l > left_l * 1.15,
                        "{label} {side_name}: expected screen-right ({right_l:.4}) > screen-left ({left_l:.4}) by >= 15%"
                    );
                }
            }
        }
    };

    let tile_z = 0.45;
    let mid_z = tile_z + 0.25;

    // 1. Direct & 2. Mirrored instance in a closed room.
    // Camera sits in `cam_cell` at x = 0.45 looking +X across the open boundary into `cell` where
    // the tile sits at x = 0.35 (total distance = (1.0 - 0.45) + 0.35 = 0.90 cells).
    let (world, cam_cell, cell) = closed_room_world();
    let tile_x = 0.35;
    let cam = Camera {
        cell: cam_cell,
        pos: [0.45, 0.5, mid_z],
        yaw: 0.0,
        pitch: 0.0,
        fov_y: FOV_Y_DEG.to_radians(),
        ..Camera::default()
    };
    // Light on the screen-left side (+Y when looking +X): left side of every dome must be brighter!
    let light_left = point_light(cell, [tile_x - 0.30, 0.5 + 0.65, mid_z], 6.0);
    // Light above the tile (+Z): top of every dome must be brighter!
    let light_top = point_light(cell, [tile_x - 0.30, 0.5, mid_z + 0.65], 6.0);

    for (label, mirror) in [("direct", false), ("mirrored_instance", true)] {
        let mut pose = Pose::new(cell, tile_x, 0.5, std::f32::consts::PI);
        pose.mirror = mirror;
        let p = MeshPlacement { mesh_id: "wall_tile", pose, z_offset: tile_z, scale: 1.0, ..Default::default() };

        let (img_l, rw, rh) = render_physical(&ctx, &world, &reg, std::slice::from_ref(&p), cam, &[light_left]);
        assert_dome_gradient(&img_l, rw, rh, &format!("{label}_lit_left"), true, None);

        let (img_t, rw, rh) = render_physical(&ctx, &world, &reg, &[p], cam, &[light_top]);
        assert_dome_gradient(&img_t, rw, rh, &format!("{label}_lit_top"), true, Some(true));
    }

    // 3. Through a mirrored portal (room_a +X -> room_b -X with flip = true).
    // Camera sits in room_a at x = 0.45 looking +X across the portal into room_b (total distance
    // to tile at room_b x = 0.35 is (1.0 - 0.45) + 0.35 = 0.90 cells, identical screen projection!).
    // Because the portal flips Y: cell_b +Y appears on screen RIGHT, and cell_b -Y appears on
    // screen LEFT! So putting the light at cell_b y = 0.5 - 0.95 illuminates the screen-LEFT side
    // of the tile as seen through the mirror portal!
    let (p_world, cell_a, cell_b) = mirrored_portal_world();
    let cam_p = Camera {
        cell: cell_a,
        pos: [0.45, 0.5, mid_z],
        yaw: 0.0,
        pitch: 0.0,
        fov_y: FOV_Y_DEG.to_radians(),
        ..Camera::default()
    };
    let p_tile = MeshPlacement {
        mesh_id: "wall_tile",
        pose: Pose::new(cell_b, 0.35, 0.5, std::f32::consts::PI),
        z_offset: tile_z,
        scale: 1.0,
        ..Default::default()
    };
    let p_light_left = point_light(cell_b, [0.35 - 0.30, 0.5 - 0.65, mid_z], 6.0);
    let p_light_top = point_light(cell_b, [0.35 - 0.30, 0.5, mid_z + 0.65], 6.0);

    let (img_pl, rw, rh) = render_physical(&ctx, &p_world, &reg, std::slice::from_ref(&p_tile), cam_p, &[p_light_left]);
    assert_dome_gradient(&img_pl, rw, rh, "mirrored_portal_lit_left", true, None);

    let (img_pt, rw, rh) = render_physical(&ctx, &p_world, &reg, &[p_tile], cam_p, &[p_light_top]);
    assert_dome_gradient(&img_pt, rw, rh, "mirrored_portal_lit_top", true, Some(true));
}

/// R52 test 3: packed tangent angles in `1016..=1023` with `sign == -1.0` (whose `u32` bits have
/// all-ones IEEE 754 `f32` exponent) decode cleanly on the GPU without NaN corruption.
#[test]
fn high_angle_negative_sign_packed_tangents_decode_cleanly_on_gpu() {
    let Some(ctx) = physical_context_or_skip("high_angle_negative_sign_packed_tangents_decode_cleanly_on_gpu") else {
        return;
    };

    // Normal (-1, 0, 0) facing camera at x = 0.14 looking +X; pick tangent angle q = 1020 with
    // w = -1.0 so packed uv2.w has bits 31..23 all set (0xFF80_0000 mask).
    let n = oct_decode_snorm16(oct_encode_snorm16([-1.0, 0.0, 0.0]));
    let t3 = decode_tangent_angle(n, 1020);
    let t4 = [t3[0], t3[1], t3[2], -1.0_f32];

    let mut solid_normal = Vec::with_capacity((MESH_TEX_SIZE * MESH_TEX_SIZE * 4) as usize);
    let ang = 30.0_f32.to_radians();
    let nx = ((ang.sin() * 0.5 + 0.5) * 255.0).round() as u8;
    let nz = ((ang.cos() * 0.5 + 0.5) * 255.0).round() as u8;
    for _ in 0..(MESH_TEX_SIZE * MESH_TEX_SIZE) {
        solid_normal.extend_from_slice(&[nx, 128, nz, 255]);
    }

    let mut pb = PartBuilder::new(0);
    pb.add_quad_uv(
        [[0.0, 0.5, 0.0], [0.0, -0.5, 0.0], [0.0, -0.5, 1.0], [0.0, 0.5, 1.0]],
        [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
        [-1.0, 0.0, 0.0],
        [0.75, 0.75, 0.75, 1.0],
        0.8,
        0.0,
    );
    let mut part = pb.finish();
    part.surface.material = 1;
    part.surface.tangents = vec![t4; part.vertices.len()];

    let mesh = MeshAsset::finish_full(
        "nan_pattern_quad",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])],
        vec![part],
        Vec::new(),
        vec![solid_normal],
        0.5,
    )
    .with_materials(vec![MeshMaterial {
        name: "m".into(),
        normal_layer: 0,
        roughness: 0.8,
        metallic: 1.0,
        ..MeshMaterial::default()
    }]);

    // Confirm the packed word actually hits the all-ones exponent range (0xFF80_0000).
    let bits = mesh.rest_bvh.tris[0].uv2[3].to_bits();
    assert_eq!(bits & 0xFF80_0000, 0xFF80_0000, "expected all-ones exponent bit pattern, got {bits:#010x}");

    let mut reg = AssetRegistry::empty();
    reg.add_mesh(mesh, false).unwrap();

    let (world, _, cell) = closed_room_world();
    let mid_z = 0.70;
    let cam = Camera {
        cell,
        pos: [0.14, 0.5, mid_z],
        yaw: 0.0,
        pitch: 0.0,
        fov_y: FOV_Y_DEG.to_radians(),
        ..Camera::default()
    };
    let p = MeshPlacement {
        mesh_id: "nan_pattern_quad",
        pose: Pose::new(cell, 0.72, 0.5, 0.0),
        z_offset: 0.45,
        scale: 1.0,
        ..Default::default()
    };
    // Light offset along +t3 vs -t3: normal map tilts +30 deg toward +t3, so +t3 light must be brighter
    // and every rendered pixel must be finite!
    let l_pos = point_light(cell, [0.42 + t3[0] * 0.5, 0.5 + t3[1] * 0.5, mid_z + t3[2] * 0.5], 4.0);
    let l_neg = point_light(cell, [0.42 - t3[0] * 0.5, 0.5 - t3[1] * 0.5, mid_z - t3[2] * 0.5], 4.0);

    let (img_pos, rw, rh) = render_physical(&ctx, &world, &reg, std::slice::from_ref(&p), cam, &[l_pos]);
    let (img_neg, _, _) = render_physical(&ctx, &world, &reg, &[p], cam, &[l_neg]);

    assert!(img_pos.iter().all(|px| px.iter().all(|c| c.is_finite())), "NaN/Inf in +t3 render");
    assert!(img_neg.iter().all(|px| px.iter().all(|c| c.is_finite())), "NaN/Inf in -t3 render");

    let cx = rw / 2;
    let cy = rh / 2;
    let lum_pos = mean_luminance(&img_pos[((cy - 8) * rw + (cx - 8)) as usize..((cy - 8) * rw + (cx + 8)) as usize]);
    let lum_neg = mean_luminance(&img_neg[((cy - 8) * rw + (cx - 8)) as usize..((cy - 8) * rw + (cx + 8)) as usize]);
    assert!(
        lum_pos > lum_neg * 1.15,
        "high-angle negative-sign tangent failed to decode: +t3 lum ({lum_pos:.4}) vs -t3 lum ({lum_neg:.4})"
    );
}

/// R52 test 4: smooth-shaded triangle with varying per-vertex normals and tangents interpolates
/// vertex tangents smoothly per pixel across the triangle on the GPU.
#[test]
fn varying_vertex_tangents_interpolate_smoothly_across_triangle() {
    let Some(ctx) = physical_context_or_skip("varying_vertex_tangents_interpolate_smoothly_across_triangle") else {
        return;
    };

    // Build a smooth coarse 12x6 UV sphere with a baked high-res normal map: unlike the exploded
    // flat sphere, every triangle here has three distinct vertex normals and three distinct vertex
    // tangents, directly exercising per-pixel tangent interpolation in `light_mesh.wgsl`.
    use manifold_assets::math::{dot3, normalize3, sub3};
    use manifold_assets::realism_kit::bake::{bake_texels, dilate};
    use manifold_assets::realism_kit::geom::MeshBuilder;
    use manifold_assets::realism_kit::gltf_writer::{KitImage, KitMaterial, KitMesh, KitNode, KitScene};

    let centre = [0.0, 0.0, 0.5];
    let mut mb = MeshBuilder::new();
    mb.add_uv_sphere(centre, 0.5, 12, 6);
    let prim = mb.finish(0);

    // Bake a strong +T (longitudinal) groove perturbation in the smooth vertex tangent frame,
    // plus smooth radial normal correction.
    let mut maps = bake_texels(&prim, 256, 256, 1, |sample, out| {
        let n_true = normalize3(sub3(sample.pos, centre));
        let ts = normalize3([dot3(n_true, sample.t), dot3(n_true, sample.b), dot3(n_true, sample.n)]);
        out[0] = [
            ((ts[0] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8,
            ((ts[1] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8,
            ((ts[2] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8,
            255,
        ];
    })
    .expect("bake smooth coarse sphere");
    dilate(&mut maps, 4, &[[128, 128, 255, 255]]);

    let mut mat = KitMaterial::new("coarse_smooth_mat");
    mat.base_color_factor = [0.5, 0.5, 0.5, 1.0];
    mat.metallic_factor = 0.0;
    mat.roughness_factor = 0.4;
    mat.normal_texture = Some(0);
    let mut scene = KitScene::new("coarse_smooth");
    let mut root = KitNode::new("coarse_smooth");
    root.mesh = Some(0);
    scene.nodes.push(root);
    scene.roots.push(0);
    scene.meshes.push(KitMesh { name: "coarse_smooth".into(), primitives: vec![prim] });
    scene.materials.push(mat);
    scene.images.push(KitImage { name: "nrm".into(), width: 256, height: 256, rgba: maps.maps[0].clone() });

    let opts = MeshImportOptions::real_scale().keep_origin().with_texture_size(TextureSize::S256);
    let coarse = load_gltf_bytes_with_options("coarse_smooth", &write_glb(&scene).unwrap(), &opts).unwrap();
    let smooth = load_gltf_bytes_with_options("smooth_ref", &write_glb(&smooth_sphere()).unwrap(), &opts).unwrap();

    // Verify triangles genuinely have distinct packed vertex tangent angles across corners.
    let varying_tris = coarse
        .rest_bvh
        .tris
        .iter()
        .filter(|t| {
            let p = t.uv2[3].to_bits();
            let q0 = p & 0x3FF;
            let q1 = (p >> 10) & 0x3FF;
            let q2 = (p >> 20) & 0x3FF;
            (p & TANGENT_PRESENT_BIT) != 0 && (q0 != q1 || q1 != q2)
        })
        .count();
    assert!(varying_tris > 20, "expected triangles with varying per-vertex tangents, got {varying_tris}");

    let mut reg = AssetRegistry::empty();
    reg.add_mesh(coarse, false).unwrap();
    reg.add_mesh(smooth, false).unwrap();

    let (world, cam_cell, cell) = closed_room_world();
    let sphere_z = 0.45;
    let center_z = sphere_z + 0.25;
    let cam = Camera {
        cell: cam_cell,
        pos: [0.65, 0.5, center_z],
        yaw: 0.0,
        pitch: 0.0,
        fov_y: FOV_Y_DEG.to_radians(),
        ..Camera::default()
    };
    let light = point_light(cell, [-0.55, 0.5 + 1.10, center_z + 0.70], 18.0);

    let (img_smooth, rw, rh) = render_physical(
        &ctx,
        &world,
        &reg,
        &[MeshPlacement {
            mesh_id: "smooth_ref",
            pose: Pose::new(cell, 0.5, 0.5, 0.0),
            z_offset: sphere_z,
            scale: 1.0,
            ..Default::default()
        }],
        cam,
        &[light],
    );
    let (img_coarse, _, _) = render_physical(
        &ctx,
        &world,
        &reg,
        &[MeshPlacement {
            mesh_id: "coarse_smooth",
            pose: Pose::new(cell, 0.5, 0.5, 0.0),
            z_offset: sphere_z,
            scale: 1.0,
            ..Default::default()
        }],
        cam,
        &[light],
    );

    let cx = rw as f32 * 0.5;
    let cy = rh as f32 * 0.5;
    let disc_r = (rh as f32) * 0.22;
    let (mut sq_err, mut ref_sq) = (0.0_f64, 0.0_f64);
    for y in 0..rh {
        for x in 0..rw {
            let dx = x as f32 + 0.5 - cx;
            let dy = y as f32 + 0.5 - cy;
            if dx * dx + dy * dy <= disc_r * disc_r {
                let la = f64::from(luma(img_smooth[(y * rw + x) as usize]));
                let lb = f64::from(luma(img_coarse[(y * rw + x) as usize]));
                sq_err += (la - lb) * (la - lb);
                ref_sq += la * la;
            }
        }
    }
    let rel_rms = (sq_err / ref_sq.max(1.0e-12)).sqrt();
    assert!(rel_rms < 0.06, "smooth coarse sphere with interpolated tangents vs ref rel RMS = {rel_rms:.4}");
}
