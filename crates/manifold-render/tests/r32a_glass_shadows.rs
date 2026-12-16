//! Tests for R32a: glTF `KHR_materials_transmission` / `KHR_materials_ior` / `KHR_materials_volume`
//! import and transmissive glass throughput in physical shadow walks (light pass and probe trace).

use manifold_assets::math::{linear_to_srgb, unpack_rgba8};
use manifold_assets::realism_kit::calibration::{build_glass_bottle, build_glass_pane};
use manifold_assets::realism_kit::gltf_writer::write_glb;
use manifold_assets::{
    AssetRegistry, AtlasImage, CoordSpace, MESH_MAT_THIN, MESH_MAT_TRANSMISSION_SHIFT, MESH_MAT_TRANSMISSIVE,
    MaterialOverride, MeshAsset, MeshImportOptions, MeshMaterial, MeshNode, MeshPlacement, NO_MESH_TEX, PartBuilder,
    TRI_FLAG_TRANSMISSIVE, TRI_MATERIAL_MASK, TRI_MATERIAL_SHIFT, load_gltf_bytes_with_report,
};
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{EdgeKind, GeometryMode, LevelMeta, Plane, Pose, SkySettings};
use manifold_render::test_support::{
    manual_exposure, physical_context_or_skip, read_resolved_linear, rel_error, render_frames, renderer_for,
};
use manifold_render::{
    DebugView, FrameScene, GBufferSample, QualityPreset, RayQuality, RenderConfig, ShadingModel, UpscaleMode,
    ev100_to_exposure,
};

const W: u32 = 160;
const H: u32 = 90;
const MAT_FLOOR: u8 = 200;
const MAT_WALL: u8 = 201;

fn phys_cfg(quality: RayQuality, debug_view: DebugView) -> RenderConfig {
    RenderConfig {
        quality,
        upscale_mode: UpscaleMode::Bilinear,
        quality_preset: QualityPreset::NativeAA,
        output_size: (W, H),
        debug_view,
        shading: ShadingModel::Physical,
        ..RenderConfig::default()
    }
}

fn luma(rgb: [f32; 3]) -> f32 {
    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
}

fn srgb_byte(lin: f32) -> u8 {
    (linear_to_srgb(lin) * 255.0).round() as u8
}

fn flat_override(lin_alb: f32, rough: f32) -> MaterialOverride {
    let b = srgb_byte(lin_alb);
    let rb = (rough.clamp(0.0, 1.0) * 255.0).round() as u8;
    let alb = AtlasImage { width: 4, height: 4, rgba: [b, b, b, 255].repeat(16) };
    let orm = AtlasImage { width: 4, height: 4, rgba: [255, rb, 0, 255].repeat(16) };
    let mut ov = MaterialOverride::new(alb);
    ov.orm = Some(orm);
    ov
}

/// Build a horizontal thin pane covering `[-half, +half]^2` at local `z = 0.0` (single quad,
/// double-sided, grounded at `z = 0` via `keep_origin` / `real_scale` using `PartBuilder`).
fn build_horizontal_pane(id: &str, half: f32, tint_lin: [f32; 3], transmission: f32, ior: f32) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.set_texture(NO_MESH_TEX);
    let col = [
        linear_to_srgb(tint_lin[0]),
        linear_to_srgb(tint_lin[1]),
        linear_to_srgb(tint_lin[2]),
        1.0,
    ];
    pb.add_quad(
        [[-half, -half, 0.0], [half, -half, 0.0], [half, half, 0.0], [-half, half, 0.0]],
        [0.0, 0.0, 1.0],
        col,
        0.05,
        0.0,
    );
    let mut part = pb.finish();
    part.surface.material = 1;
    let mat_def = MeshMaterial {
        roughness: 0.05,
        metallic: 0.0,
        double_sided: true,
        transmission,
        ior,
        ..MeshMaterial::default()
    };
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish_full_with_options(
        id,
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![part],
        Vec::new(),
        Vec::new(),
        MeshImportOptions::scale(1.0).keep_origin(),
    )
    .with_materials(vec![mat_def])
}

/// Test 1: Kit thin glass pane and solid glass bottle import cleanly via glTF with exact
/// `GpuMeshMaterial` flags/IOR/volume packing and `TRI_FLAG_TRANSMISSIVE` on glass triangles;
/// glTF `BLEND` without transmission stays alpha cut-out.
#[test]
fn gltf_import_glass_pane_bottle_and_blend_rule() {
    let opts = MeshImportOptions::real_scale().keep_origin();

    // 1. Kit thin glass pane (`KHR_materials_transmission` + `KHR_materials_ior`, no volume).
    let pane_glb = write_glb(&build_glass_pane()).expect("write pane glb");
    let (pane_asset, pane_report) =
        load_gltf_bytes_with_report("kit_glass_pane", &pane_glb, &opts).expect("import pane");
    assert!(
        pane_report.dropped.iter().all(|d| !d.contains("KHR_materials_")),
        "pane dropped KHR glass extension: {:?}",
        pane_report.dropped
    );

    // 2. Kit solid glass bottle (`KHR_materials_transmission` + `KHR_materials_ior` + `KHR_materials_volume`).
    let bottle_glb = write_glb(&build_glass_bottle()).expect("write bottle glb");
    let (bottle_asset, bottle_report) =
        load_gltf_bytes_with_report("kit_glass_bottle", &bottle_glb, &opts).expect("import bottle");
    assert!(
        bottle_report.dropped.iter().all(|d| !d.contains("KHR_materials_")),
        "bottle dropped KHR glass extension: {:?}",
        bottle_report.dropped
    );

    // Register both and build a GPU frame so we inspect both `GpuMeshMaterial` and `GpuMeshTri`.
    let mut wb = WorldBuilder::new();
    let r = wb.euclidean_room(2, 1, 0.0, 2.0, mat::CONCRETE, mat::PLASTER, mat::SKY, false, 0);
    let world = wb.finish(LevelMeta::default());

    let mut reg = AssetRegistry::empty();
    reg.add_mesh(pane_asset, false).expect("add pane");
    reg.add_mesh(bottle_asset, false).expect("add bottle");

    let pane_frame = reg.build_gpu_frame(
        &world,
        &[MeshPlacement {
            mesh_id: "kit_glass_pane",
            pose: Pose::new(r.at(0, 0), 0.5, 0.5, 0.0),
            ..Default::default()
        }],
    );
    let mut pane_glass_tris = 0usize;
    let mut pane_opaque_tris = 0usize;
    let mut pane_mat_id = 0usize;
    for ti in 0..pane_frame.tri_count() {
        let tri = pane_frame.tri(ti as u32).expect("pane tri");
        let mid = ((tri.material >> TRI_MATERIAL_SHIFT) & TRI_MATERIAL_MASK) as usize;
        if (tri.material & TRI_FLAG_TRANSMISSIVE) != 0 {
            pane_glass_tris += 1;
            pane_mat_id = mid;
        } else {
            pane_opaque_tris += 1;
        }
    }
    assert!(pane_glass_tris >= 2, "expected transmissive pane tris, got {pane_glass_tris}");
    assert!(pane_opaque_tris >= 12, "expected opaque frame tris, got {pane_opaque_tris}");
    let g_pane = reg.mesh_materials[pane_mat_id];
    assert_ne!(g_pane.flags[0] & MESH_MAT_TRANSMISSIVE, 0, "pane missing MESH_MAT_TRANSMISSIVE");
    assert_ne!(g_pane.flags[0] & MESH_MAT_THIN, 0, "thin pane missing MESH_MAT_THIN");
    assert_eq!((g_pane.flags[1] >> MESH_MAT_TRANSMISSION_SHIFT) & 0xFF, 255);
    assert!((g_pane.params[3] - 1.5).abs() < 1.0e-5, "pane IOR {}", g_pane.params[3]);
    assert_eq!(g_pane.flags[2], 0, "thin pane should have zero attenuation colour word");
    assert_eq!(g_pane.flags[3], 0, "thin pane should have zero attenuation distance word");

    let bottle_frame = reg.build_gpu_frame(
        &world,
        &[MeshPlacement {
            mesh_id: "kit_glass_bottle",
            pose: Pose::new(r.at(1, 0), 0.5, 0.5, 0.0),
            ..Default::default()
        }],
    );
    let bottle_first = bottle_frame.instances[0].meta[3] as usize;
    assert!(bottle_frame.tri_count() > bottle_first, "expected bottle triangles");
    let mut bottle_mat_id = 0usize;
    for ti in bottle_first..bottle_frame.tri_count() {
        let tri = bottle_frame.tri(ti as u32).expect("bottle tri");
        assert_ne!(tri.material & TRI_FLAG_TRANSMISSIVE, 0, "every bottle triangle must carry TRI_FLAG_TRANSMISSIVE");
        bottle_mat_id = ((tri.material >> TRI_MATERIAL_SHIFT) & TRI_MATERIAL_MASK) as usize;
    }
    let g_bot = reg.mesh_materials[bottle_mat_id];
    assert_ne!(g_bot.flags[0] & MESH_MAT_TRANSMISSIVE, 0, "bottle missing MESH_MAT_TRANSMISSIVE");
    assert_eq!(g_bot.flags[0] & MESH_MAT_THIN, 0, "solid bottle must NOT set MESH_MAT_THIN");
    assert_eq!((g_bot.flags[1] >> MESH_MAT_TRANSMISSION_SHIFT) & 0xFF, 255);
    assert!((g_bot.params[3] - 1.5).abs() < 1.0e-5, "bottle IOR {}", g_bot.params[3]);
    let att_col = unpack_rgba8(g_bot.flags[2]);
    let att_dist = f32::from_bits(g_bot.flags[3]);
    assert!((att_col[0] - 0.75).abs() <= 1.0 / 255.0 + 1.0e-5, "att_col.r = {}", att_col[0]);
    assert!((att_col[1] - 0.90).abs() <= 1.0 / 255.0 + 1.0e-5, "att_col.g = {}", att_col[1]);
    assert!((att_col[2] - 0.78).abs() <= 1.0 / 255.0 + 1.0e-5, "att_col.b = {}", att_col[2]);
    assert!((att_dist - 0.15).abs() < 1.0e-6, "att_dist = {att_dist}");

    // Helper to pack a single-triangle GLB with custom material JSON (to test `alphaMode: "BLEND"`).
    let make_single_tri_glb = |mat_json: &str| -> Vec<u8> {
        let pos: [f32; 9] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let mut bin = Vec::with_capacity(36);
        for f in pos {
            bin.extend_from_slice(&f.to_le_bytes());
        }
        let json_str = format!(
            r#"{{"asset":{{"version":"2.0"}},"buffers":[{{"byteLength":{}}}],"bufferViews":[{{"buffer":0,"byteOffset":0,"byteLength":{}}}],"accessors":[{{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]}}],"materials":[{}],"meshes":[{{"primitives":[{{"attributes":{{"POSITION":0}},"material":0}}]}}],"nodes":[{{"mesh":0}}],"scenes":[{{"nodes":[0]}}],"scene":0}}"#,
            bin.len(),
            bin.len(),
            mat_json
        );
        let mut json_bytes = json_str.into_bytes();
        while !json_bytes.len().is_multiple_of(4) {
            json_bytes.push(b' ');
        }
        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }
        let total = 12 + 8 + json_bytes.len() + 8 + bin.len();
        let mut glb = Vec::with_capacity(total);
        glb.extend_from_slice(b"glTF");
        glb.extend_from_slice(&2u32.to_le_bytes());
        glb.extend_from_slice(&(total as u32).to_le_bytes());
        glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
        glb.extend_from_slice(b"JSON");
        glb.extend_from_slice(&json_bytes);
        glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        glb.extend_from_slice(b"BIN\0");
        glb.extend_from_slice(&bin);
        glb
    };

    // 3. glTF `BLEND` without `KHR_materials_transmission` stays alpha cut-out (0.5).
    let blend_glb = make_single_tri_glb(r#"{"name":"blend_plain","alphaMode":"BLEND"}"#);
    let (blend_asset, _) = load_gltf_bytes_with_report("blend_plain", &blend_glb, &opts).expect("import blend");
    assert!((blend_asset.materials[0].alpha_cutoff - 0.5).abs() < 1.0e-5);
    assert_eq!(blend_asset.materials[0].transmission, 0.0);
    assert_eq!(blend_asset.materials[0].to_gpu(|w| w).flags[0] & MESH_MAT_TRANSMISSIVE, 0);

    // 4. glTF `BLEND` WITH `KHR_materials_transmission` clears alpha cut-out and becomes thin glass.
    let blend_glass_glb = make_single_tri_glb(
        r#"{"name":"blend_glass","alphaMode":"BLEND","extensions":{"KHR_materials_transmission":{"transmissionFactor":0.85}}}"#,
    );
    let (bg_asset, _) =
        load_gltf_bytes_with_report("blend_glass", &blend_glass_glb, &opts).expect("import blend glass");
    assert_eq!(bg_asset.materials[0].alpha_cutoff, 0.0);
    assert!((bg_asset.materials[0].transmission - 0.85).abs() < 1.0e-5);
    let g_bg = bg_asset.materials[0].to_gpu(|w| w);
    assert_ne!(g_bg.flags[0] & MESH_MAT_TRANSMISSIVE, 0);
    assert_ne!(g_bg.flags[0] & MESH_MAT_THIN, 0);
}

/// Test 2: Sun shadow through clear and tinted thin glass panes casts a tinted/attenuated bright
/// patch onto the floor matching `tint * T * (1 - F0)` within 5% on every RGB channel.
#[test]
fn sun_shadow_through_clear_and_tinted_glass_matches_transmittance() {
    let Some(ctx) = physical_context_or_skip("sun_shadow_through_clear_and_tinted_glass_matches_transmittance") else {
        return;
    };

    let mut wb = WorldBuilder::new();
    let patch = wb.euclidean_room(5, 5, 0.0, 3.0, MAT_FLOOR, MAT_WALL, mat::SKY, false, 0);
    // Nearly overhead sun with black sky gradient so ONLY direct sunlight reaches the floor.
    let s_raw = [-0.08f32, 0.0, 0.9968];
    let s_len = (s_raw[0] * s_raw[0] + s_raw[1] * s_raw[1] + s_raw[2] * s_raw[2]).sqrt();
    let sky = SkySettings {
        enabled: true,
        zenith_color: [0.0; 3],
        horizon_color: [0.0; 3],
        sun_intensity: 0.0,
        sun_dir: [s_raw[0] / s_len, s_raw[1] / s_len, s_raw[2] / s_len],
        sun_color: [1.0, 1.0, 1.0],
        sun_illuminance_lux: 100_000.0,
        ..SkySettings::default()
    };
    let world = wb.finish(LevelMeta {
        name: "r32a_glass_sun_shadow".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky,
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let packed = pack_cells(&world, &LightBake::flat(world.len(), 0.0));

    let tinted_lin = [0.80f32, 0.25, 0.15];
    let tinted_t = 0.85f32;
    let tinted_ior = 1.60f32;

    let mut reg = AssetRegistry::empty();
    reg.set_material_override(MAT_FLOOR, flat_override(0.5, 1.0)).expect("floor ov");
    reg.set_material_override(MAT_WALL, flat_override(0.5, 1.0)).expect("wall ov");
    reg.add_mesh(build_horizontal_pane("glass_clear", 0.48, [1.0, 1.0, 1.0], 1.0, 1.5), false).expect("clear");
    reg.add_mesh(build_horizontal_pane("glass_tinted", 0.48, tinted_lin, tinted_t, tinted_ior), false).expect("tinted");
    reg.add_mesh(build_horizontal_pane("opaque_shutter", 0.48, [1.0, 1.0, 1.0], 0.0, 1.5), false).expect("opaque");

    let mid = patch.at(2, 2);
    // Camera at z = 0.45 looking straight down at the floor patch beneath the pane at z = 0.80.
    let cam = Camera { cell: mid, pos: [0.5, 0.5, 0.45], yaw: 0.0, pitch: -1.5, ..Camera::default() };
    let ev100 = 14.0;
    let p_exp = ev100_to_exposure(ev100);
    let post = manual_exposure(ev100);

    let measure_floor_rgb = |mesh_id: Option<&str>| -> [f32; 3] {
        let mut r = renderer_for(&ctx, phys_cfg(RayQuality::High, DebugView::None));
        r.set_probe_updates(false);
        r.upload_cells(&ctx.device, &ctx.queue, &packed);
        r.upload_material_overrides(&ctx.device, &ctx.queue, &reg);
        r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);

        let frame = mesh_id.map(|id| {
            reg.build_gpu_frame(
                &world,
                &[MeshPlacement {
                    mesh_id: id,
                    pose: Pose::new(mid, 0.5, 0.5, 0.0),
                    z_offset: 0.80,
                    ..Default::default()
                }],
            )
        });
        let _ = render_frames(&ctx, &mut r, 8, |reset| FrameScene {
            world: Some(&world),
            camera: cam,
            meshes: frame.as_ref(),
            sky,
            fog_density: 0.0,
            post,
            reset_history: reset,
            ..FrameScene::default()
        });
        let lin = read_resolved_linear(&ctx, &r);
        let g = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");
        let (rw, rh) = r.render_size();
        let mut sum = [0.0f64; 3];
        let mut cnt = 0usize;
        for y in (rh / 2 - 10)..(rh / 2 + 10) {
            for x in (rw / 2 - 10)..(rw / 2 + 10) {
                let idx = (y * rw + x) as usize;
                let gs = g.samples[idx];
                if gs.surf == GBufferSample::SURF_FLOOR && gs.cell == mid {
                    for ch in 0..3 {
                        sum[ch] += f64::from(lin[idx][ch]) / f64::from(p_exp);
                    }
                    cnt += 1;
                }
            }
        }
        assert!(cnt >= 200, "{mesh_id:?}: too few floor pixels ({cnt})");
        [
            (sum[0] / cnt as f64) as f32,
            (sum[1] / cnt as f64) as f32,
            (sum[2] / cnt as f64) as f32,
        ]
    };

    let open = measure_floor_rgb(None);
    let clear = measure_floor_rgb(Some("glass_clear"));
    let tinted = measure_floor_rgb(Some("glass_tinted"));
    let opaque = measure_floor_rgb(Some("opaque_shutter"));

    let f0_clear = ((1.5f32 - 1.0) / (1.5 + 1.0)).powi(2);
    let exp_clear = 1.0 * (1.0 - f0_clear);
    let f0_tinted = ((tinted_ior - 1.0) / (tinted_ior + 1.0)).powi(2);
    let exp_tinted = [
        tinted_lin[0] * tinted_t * (1.0 - f0_tinted),
        tinted_lin[1] * tinted_t * (1.0 - f0_tinted),
        tinted_lin[2] * tinted_t * (1.0 - f0_tinted),
    ];

    eprintln!(
        "R32a sun shadow: open={open:?}, clear={clear:?} (ratio={:?}, exp={exp_clear:.4}), \
         tinted={tinted:?} (ratio={:?}, exp={exp_tinted:?}), opaque={opaque:?}",
        [clear[0] / open[0], clear[1] / open[1], clear[2] / open[2]],
        [tinted[0] / open[0], tinted[1] / open[1], tinted[2] / open[2]],
    );

    assert!(luma(open) > 5000.0, "expected bright open sunlit floor, got {open:?}");
    assert!(luma(opaque) < 0.02 * luma(open), "opaque shutter failed to block sun: {opaque:?}");
    for ch in 0..3 {
        let rc = clear[ch] / open[ch];
        let ec = rel_error(rc, exp_clear);
        assert!(ec <= 0.05, "clear glass ch {ch}: ratio={rc:.4} vs exp={exp_clear:.4} (rel={ec:.4})");

        let rt = tinted[ch] / open[ch];
        let et = rel_error(rt, exp_tinted[ch]);
        assert!(et <= 0.05, "tinted glass ch {ch}: ratio={rt:.4} vs exp={:.4} (rel={et:.4})", exp_tinted[ch]);
    }
}

/// Test 3: Sunlight passing through a glass skylight window into room A bounces through `probe.wgsl`
/// into adjacent roofed room B (whereas an opaque cover blocks it completely).
#[test]
fn windowed_room_glass_sun_bounces_into_probes() {
    let Some(ctx) = physical_context_or_skip("windowed_room_glass_sun_bounces_into_probes") else {
        return;
    };

    let mut wb = WorldBuilder::new();
    let a = wb.add_cell();
    let b = wb.add_cell();
    for (id, ceil_mat) in [(a, mat::SKY), (b, mat::CEIL_TILE)] {
        let c = wb.cell_mut(id);
        c.floor = Plane::flat(0.0);
        c.ceil = Plane::flat(2.0);
        c.floor_mat = MAT_FLOOR;
        c.wall_mat = MAT_WALL;
        c.ceil_mat = ceil_mat;
    }
    wb.link(a, 0, b, 2, EdgeKind::Open);

    // Nearly overhead sun shining straight into cell A's floor (never directly into roofed B),
    // black sky gradient so probe bounce comes strictly from sunlit floor through the skylight.
    let sky = SkySettings {
        enabled: true,
        zenith_color: [0.0; 3],
        horizon_color: [0.0; 3],
        sun_intensity: 0.0,
        sun_dir: [-0.05, 0.0, 0.998_749_2],
        sun_color: [1.0, 1.0, 1.0],
        sun_illuminance_lux: 100_000.0,
        ..SkySettings::default()
    };
    let world = wb.finish(LevelMeta {
        name: "r32a_window_probes".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky,
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let packed = pack_cells(&world, &LightBake::flat(world.len(), 0.0));

    let glass_t = 0.95f32;
    let mut reg = AssetRegistry::empty();
    reg.set_material_override(MAT_FLOOR, flat_override(0.75, 1.0)).expect("floor");
    reg.set_material_override(MAT_WALL, flat_override(0.75, 1.0)).expect("wall");
    reg.add_mesh(build_horizontal_pane("skylight_glass", 0.50, [1.0, 1.0, 1.0], glass_t, 1.5), false)
        .expect("skylight glass");
    reg.add_mesh(build_horizontal_pane("skylight_opaque", 0.50, [1.0, 1.0, 1.0], 0.0, 1.5), false)
        .expect("skylight opaque");

    let post = manual_exposure(9.0);
    let p_exp = ev100_to_exposure(9.0);
    let cam_b = Camera { cell: b, pos: [0.5, 0.5, 1.2], yaw: 0.0, pitch: -1.5, ..Camera::default() };

    let measure_b_indirect = |cover: Option<&str>| -> f32 {
        let mut r = renderer_for(&ctx, phys_cfg(RayQuality::Low, DebugView::DiffuseIrradiance));
        r.upload_cells(&ctx.device, &ctx.queue, &packed);
        r.upload_material_overrides(&ctx.device, &ctx.queue, &reg);
        r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);

        let frame = cover.map(|id| {
            reg.build_gpu_frame(
                &world,
                &[MeshPlacement {
                    mesh_id: id,
                    pose: Pose::new(a, 0.5, 0.5, 0.0),
                    z_offset: 1.85,
                    ..Default::default()
                }],
            )
        });
        let warm_scene = FrameScene {
            world: Some(&world),
            camera: cam_b,
            meshes: frame.as_ref(),
            sky,
            fog_density: 0.0,
            post,
            reset_history: true,
            ..FrameScene::default()
        };
        assert_eq!(r.warm_up_lighting(&ctx.device, &ctx.queue, &warm_scene, 48), 48);
        let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &warm_scene);
        let lin = read_resolved_linear(&ctx, &r);
        let g = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");
        let mut sum = 0.0f64;
        let mut cnt = 0usize;
        for (gs, px) in g.samples.iter().zip(&lin) {
            if gs.cell == b && gs.surf == GBufferSample::SURF_FLOOR {
                sum += f64::from(luma([px[0], px[1], px[2]])) / f64::from(p_exp);
                cnt += 1;
            }
        }
        assert!(cnt >= 200, "cover={cover:?}: too few B floor pixels ({cnt})");
        (sum / cnt as f64) as f32
    };

    let e_open = measure_b_indirect(None);
    let e_glass = measure_b_indirect(Some("skylight_glass"));
    let e_opaque = measure_b_indirect(Some("skylight_opaque"));
    let ratio = e_glass / e_open.max(1.0e-6);
    let exp_ratio = glass_t * (1.0 - 0.04);
    eprintln!(
        "R32a probe window bounce: E_B(open)={e_open:.2}, E_B(glass)={e_glass:.2} (ratio={ratio:.4}, exp~={exp_ratio:.4}), \
         E_B(opaque)={e_opaque:.4}"
    );

    assert!(e_open > 500.0, "expected strong open skylight bounce in B: {e_open:.2}");
    assert!(e_opaque < 0.02 * e_open, "opaque cover should block probe bounce: {e_opaque:.4}");
    assert!(
        (0.75..=1.05).contains(&ratio),
        "glass-windowed probe bounce ratio {ratio:.4} outside [0.75, 1.05] (exp~={exp_ratio:.4})"
    );
}
