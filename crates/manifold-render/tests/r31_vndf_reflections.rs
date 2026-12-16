//! GPU tests for R31: GGX visible-normal (VNDF) reflection sampling, rough specular probe
//! fallback with Lagarde specular occlusion, and sampled-emitter roughness split.

use manifold_assets::{
    AssetRegistry, AtlasImage, CoordSpace, MaterialOverride, MeshAsset, MeshMaterial, MeshNode, MeshPlacement,
    NO_MESH_TEX, PartBuilder,
};
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{GeometryMode, LevelMeta, Light, Pose, SkySettings};
use manifold_light::{BakeConfig, bake};
use manifold_render::test_support::{
    manual_exposure, physical_context_or_skip, read_light_targets, read_resolved_linear, renderer_for,
};
use manifold_render::{
    DebugView, FrameScene, GBufferSample, QualityPreset, RayQuality, RenderConfig, STYL_TO_NITS, ShadingModel,
    UpscaleMode, ev100_to_exposure,
};

const W: u32 = 160;
const H: u32 = 90;
const MAT_BLACK: u8 = 200;

fn phys_cfg(quality: RayQuality) -> RenderConfig {
    RenderConfig {
        quality,
        upscale_mode: UpscaleMode::Bilinear,
        quality_preset: QualityPreset::NativeAA,
        output_size: (W, H),
        debug_view: DebugView::None,
        shading: ShadingModel::Physical,
        ..RenderConfig::default()
    }
}

fn luma(rgb: [f32; 3]) -> f32 {
    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
}

fn flat_override(albedo_byte: u8, rough_byte: u8) -> MaterialOverride {
    let alb = AtlasImage { width: 4, height: 4, rgba: [albedo_byte, albedo_byte, albedo_byte, 255].repeat(16) };
    let orm = AtlasImage { width: 4, height: 4, rgba: [255, rough_byte, 0, 255].repeat(16) };
    let mut ov = MaterialOverride::new(alb);
    ov.orm = Some(orm);
    ov
}

/// Build an inward-facing emissive box lining a `3x3x2` room (centred at cell `(1, 1)`).
/// Black albedo (`0.0`) with uniform emissive radiance gives an exact constant-radiance
/// white furnace `L(w) == L_e` with zero bounce amplification.
fn build_furnace_shell(id: &str, emissive_strength: f32) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.set_texture(NO_MESH_TEX);
    let col = [0.0, 0.0, 0.0, 1.0];
    let hx = 1.40f32;
    let hy = 1.40f32;
    let z0 = 0.04f32;
    let z1 = 1.96f32;
    // Floor (+z), ceiling (-z), -x wall (+x), +x wall (-x), -y wall (+y), +y wall (-y).
    pb.add_quad([[-hx, -hy, z0], [hx, -hy, z0], [hx, hy, z0], [-hx, hy, z0]], [0.0, 0.0, 1.0], col, 1.0, 0.0);
    pb.add_quad([[-hx, hy, z1], [hx, hy, z1], [hx, -hy, z1], [-hx, -hy, z1]], [0.0, 0.0, -1.0], col, 1.0, 0.0);
    pb.add_quad([[-hx, hy, z0], [-hx, -hy, z0], [-hx, -hy, z1], [-hx, hy, z1]], [1.0, 0.0, 0.0], col, 1.0, 0.0);
    pb.add_quad([[hx, -hy, z0], [hx, hy, z0], [hx, hy, z1], [hx, -hy, z1]], [-1.0, 0.0, 0.0], col, 1.0, 0.0);
    pb.add_quad([[-hx, -hy, z0], [hx, -hy, z0], [hx, -hy, z1], [-hx, -hy, z1]], [0.0, 1.0, 0.0], col, 1.0, 0.0);
    pb.add_quad([[hx, hy, z0], [-hx, hy, z0], [-hx, hy, z1], [hx, hy, z1]], [0.0, -1.0, 0.0], col, 1.0, 0.0);
    let mut part = pb.finish();
    part.surface.material = 1;
    let mat_def = MeshMaterial {
        roughness: 1.0,
        metallic: 0.0,
        emissive: [emissive_strength; 3],
        double_sided: true,
        ..MeshMaterial::default()
    };
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish_full(id, "test", "test", CoordSpace::ManifoldZUp, nodes, vec![part], Vec::new(), Vec::new(), z1)
        .with_materials(vec![mat_def])
}

/// Build a metallic UV sphere using an explicit `MeshMaterial` so roughness and `metallic = 1.0`
/// are exact without any heuristic clamping.
fn build_metal_sphere(id: &str, radius: f32, base: [f32; 3], rough: f32) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.set_texture(NO_MESH_TEX);
    pb.set_metallic(1.0);
    pb.add_uv_sphere([0.0, 0.0, radius], radius, 20, 32, [base[0], base[1], base[2], 1.0], rough, 0.0);
    let mut part = pb.finish();
    part.surface.material = 1;
    let mat_def = MeshMaterial { roughness: rough, metallic: 1.0, ..MeshMaterial::default() };
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish_full(
        id,
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![part],
        Vec::new(),
        Vec::new(),
        radius * 2.0,
    )
    .with_materials(vec![mat_def])
}

/// Build a flat horizontal metallic plate at `z = 0.02` covering `[-half, +half]^2`.
fn build_metal_plate(id: &str, half: f32, rough: f32) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.set_texture(NO_MESH_TEX);
    pb.set_metallic(1.0);
    pb.add_box([-half, -half, 0.01], [half, half, 0.04], [1.0, 1.0, 1.0, 1.0], rough, 0.0);
    let mut part = pb.finish();
    part.surface.material = 1;
    let mat_def = MeshMaterial { roughness: rough, metallic: 1.0, ..MeshMaterial::default() };
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish_full(id, "test", "test", CoordSpace::ManifoldZUp, nodes, vec![part], Vec::new(), Vec::new(), 0.04)
        .with_materials(vec![mat_def])
}

/// Build a small vertical emissive panel facing `+x` of size `2*half x 2*half`, grounded at `z = 0`.
fn build_emissive_patch(id: &str, half: f32, strength: f32) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.set_texture(NO_MESH_TEX);
    pb.add_quad(
        [
            [0.0, half, 0.0],
            [0.0, -half, 0.0],
            [0.0, -half, 2.0 * half],
            [0.0, half, 2.0 * half],
        ],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        1.0,
        0.0,
    );
    let mut part = pb.finish();
    part.surface.material = 1;
    let mat_def = MeshMaterial {
        roughness: 1.0,
        metallic: 0.0,
        emissive: [strength; 3],
        double_sided: true,
        ..MeshMaterial::default()
    };
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish_full(
        id,
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![part],
        Vec::new(),
        Vec::new(),
        2.0 * half,
    )
    .with_materials(vec![mat_def])
}

/// Test 1: White furnace directional albedo across VNDF (`0.1, 0.35, 0.55`) and probe rough
/// specular (`0.7, 0.9`) stays conserved (`<= 1.05`) with no dark cliff across `0.6`.
#[test]
fn white_furnace_directional_albedo_across_roughness() {
    let Some(ctx) = physical_context_or_skip("white_furnace_directional_albedo_across_roughness") else {
        return;
    };

    let mut b = WorldBuilder::new();
    let room = b.euclidean_room(3, 3, 0.0, 2.0, MAT_BLACK, MAT_BLACK, MAT_BLACK, false, 0);
    let world = b.finish(LevelMeta {
        name: "r31_white_furnace".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky: SkySettings { enabled: false, ..SkySettings::default() },
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let packed = pack_cells(&world, &LightBake::flat(world.len(), 0.0));

    let emissive_strength = 0.2f32;
    let l_e = emissive_strength * STYL_TO_NITS;
    let roughs = [0.10f32, 0.35, 0.55, 0.70, 0.90];
    let ids = ["sph_010", "sph_035", "sph_055", "sph_070", "sph_090"];

    let mut reg = AssetRegistry::empty();
    reg.set_material_override(MAT_BLACK, flat_override(0, 255)).expect("black ov");
    reg.add_mesh(build_furnace_shell("furnace_shell", emissive_strength), false).expect("shell");
    for (&id, &r) in ids.iter().zip(&roughs) {
        reg.add_mesh(build_metal_sphere(id, 0.26, [1.0, 1.0, 1.0], r), false).expect("sphere");
    }

    let shell_only = reg.build_gpu_frame(
        &world,
        &[MeshPlacement {
            mesh_id: "furnace_shell",
            pose: Pose::new(room.at(1, 1), 0.5, 0.5, 0.0),
            ..Default::default()
        }],
    );

    let ev100 = 9.0;
    let p_exp = ev100_to_exposure(ev100);
    let post = manual_exposure(ev100);
    let cam = Camera { cell: room.at(0, 1), pos: [0.55, 0.5, 1.0], yaw: 0.0, pitch: 0.0, ..Camera::default() };

    let mut r = renderer_for(&ctx, phys_cfg(RayQuality::High));
    r.upload_cells(&ctx.device, &ctx.queue, &packed);
    r.upload_material_overrides(&ctx.device, &ctx.queue, &reg);
    r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);

    // Warm up the probes inside the exact uniform emissive shell so probes hold L(w) == L_e.
    let warm_scene = FrameScene {
        world: Some(&world),
        camera: cam,
        meshes: Some(&shell_only),
        sky: world.meta.sky,
        fog_density: 0.0,
        post,
        reset_history: true,
        ..FrameScene::default()
    };
    assert_eq!(r.warm_up_lighting(&ctx.device, &ctx.queue, &warm_scene, 48), 48);

    let mut albedos = [0.0f32; 5];
    for (si, (&id, &rough)) in ids.iter().zip(&roughs).enumerate() {
        let frame = reg.build_gpu_frame(
            &world,
            &[
                MeshPlacement {
                    mesh_id: "furnace_shell",
                    pose: Pose::new(room.at(1, 1), 0.5, 0.5, 0.0),
                    ..Default::default()
                },
                MeshPlacement {
                    mesh_id: id,
                    pose: Pose::new(room.at(1, 1), 0.5, 0.5, 0.0),
                    z_offset: 0.74,
                    ..Default::default()
                },
            ],
        );
        let frames = 32u32;
        let mut lum_sum = Vec::new();
        let mut g_samples = Vec::new();
        let mut spec_a_sum = 0.0f64;
        let mut spec_a_cnt = 0usize;
        let mut rw = 0u32;
        let mut rh = 0u32;
        for f_idx in 0..frames {
            let scene = FrameScene {
                world: Some(&world),
                camera: cam,
                meshes: Some(&frame),
                sky: world.meta.sky,
                fog_density: 0.0,
                post,
                reset_history: f_idx == 0,
                ..FrameScene::default()
            };
            let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
            let lin = read_resolved_linear(&ctx, &r);
            if f_idx == 0 {
                let (w, h) = r.render_size();
                rw = w;
                rh = h;
                lum_sum = vec![0.0f64; lin.len()];
                g_samples = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer").samples;
                let lt = read_light_targets(&ctx, &r);
                for (i, gs) in g_samples.iter().enumerate() {
                    if gs.surf == GBufferSample::SURF_MESH && gs.cell == room.at(1, 1) && gs.t < 1.3 {
                        spec_a_sum += f64::from(lt.spec[i][3]);
                        spec_a_cnt += 1;
                    }
                }
            }
            for (acc, px) in lum_sum.iter_mut().zip(&lin) {
                assert!(px.iter().all(|v| v.is_finite() && *v >= 0.0), "non-finite pixel at rough={rough}: {px:?}");
                *acc += f64::from(luma([px[0], px[1], px[2]]));
            }
        }
        assert!(spec_a_cnt >= 60, "sphere rough={rough} too small: {spec_a_cnt} px");
        let mean_spec_a = (spec_a_sum / spec_a_cnt as f64) as f32;
        if rough < 0.6 {
            assert!(mean_spec_a >= 0.0, "expected VNDF ray (spec.a >= 0) at rough={rough}, got {mean_spec_a}");
        } else {
            assert!(mean_spec_a < 0.0, "expected probe fallback (spec.a < 0) at rough={rough}, got {mean_spec_a}");
        }

        // Sample the sphere's central front-facing pixels (hit distance < 0.90 cells so normal faces -x).
        let mut sx = 0u64;
        let mut sy = 0u64;
        let mut sc = 0u64;
        for y in 0..rh {
            for x in 0..rw {
                let gs = g_samples[(y * rw + x) as usize];
                if gs.surf == GBufferSample::SURF_MESH && gs.cell == room.at(1, 1) && gs.t < 1.3 {
                    sx += u64::from(x);
                    sy += u64::from(y);
                    sc += 1;
                }
            }
        }
        let cx = (sx / sc) as u32;
        let cy = (sy / sc) as u32;
        let mut total = 0.0f64;
        let mut used = 0usize;
        for y in (cy - 4)..(cy + 4) {
            for x in (cx - 4)..(cx + 4) {
                let idx = (y * rw + x) as usize;
                let gs = g_samples[idx];
                if gs.surf == GBufferSample::SURF_MESH && gs.cell == room.at(1, 1) && gs.t < 1.3 {
                    total += lum_sum[idx] / (f64::from(frames) * f64::from(p_exp));
                    used += 1;
                }
            }
        }
        assert!(used >= 32, "sphere rough={rough} centre patch too small: {used}");
        let mean_l = (total / used as f64) as f32;
        let dir_alb = mean_l / l_e;
        albedos[si] = dir_alb;
        eprintln!(
            "R31 furnace rough={rough:.2}: mean_L={mean_l:.2}, L_e={l_e:.2}, dir_albedo={dir_alb:.4}, spec_a={mean_spec_a:.3}"
        );
        assert!(dir_alb <= 1.05, "white furnace energy gain at rough={rough:.2}: dir_albedo={dir_alb:.4} > 1.05");
        assert!(dir_alb >= 0.88, "white furnace energy loss at rough={rough:.2}: dir_albedo={dir_alb:.4} < 0.88");
    }

    let boundary_gap = (albedos[2] - albedos[3]).abs();
    eprintln!(
        "R31 rough=0.55 vs 0.70 boundary: a(0.55)={:.4}, a(0.70)={:.4}, gap={boundary_gap:.4}",
        albedos[2], albedos[3]
    );
    assert!(
        boundary_gap <= 0.10,
        "cliff across REFLECT_MAX_ROUGHNESS=0.6: a(0.55)={:.4}, a(0.70)={:.4}, gap={boundary_gap:.4}",
        albedos[2],
        albedos[3]
    );
}

/// Test 2: Glossy metallic sphere (`rough = 0.1` vs `0.45`) reflecting a small bright light patch
/// widens its specular lobe smoothly with roughness and produces no NaN/Inf or fireflies.
#[test]
fn glossy_sphere_lobe_widens_without_fireflies() {
    let Some(ctx) = physical_context_or_skip("glossy_sphere_lobe_widens_without_fireflies") else {
        return;
    };

    let mut b = WorldBuilder::new();
    let room = b.euclidean_room(3, 3, 0.0, 2.0, MAT_BLACK, MAT_BLACK, MAT_BLACK, false, 0);
    let world = b.finish(LevelMeta {
        name: "r31_lobe_width".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky: SkySettings { enabled: false, ..SkySettings::default() },
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let packed = pack_cells(&world, &LightBake::flat(world.len(), 0.0));

    let patch_half = 0.28f32;
    let mut reg = AssetRegistry::empty();
    reg.set_material_override(MAT_BLACK, flat_override(0, 255)).expect("black ov");
    reg.add_mesh(build_emissive_patch("light_patch", patch_half, 1.5), false).expect("patch");
    reg.add_mesh(build_metal_sphere("sph_sharp", 0.30, [0.92, 0.92, 0.92], 0.10), false).expect("sharp");
    reg.add_mesh(build_metal_sphere("sph_rough", 0.30, [0.92, 0.92, 0.92], 0.45), false).expect("rough");

    let ev100 = 10.0;
    let p_exp = ev100_to_exposure(ev100);
    let post = manual_exposure(ev100);
    let cam = Camera { cell: room.at(0, 1), pos: [0.65, 0.5, 1.0], yaw: 0.0, pitch: 0.0, ..Camera::default() };

    let measure_sphere = |mesh_id: &str| -> (f32, f32, f32) {
        let mut r = renderer_for(&ctx, phys_cfg(RayQuality::High));
        r.set_probe_updates(false);
        r.upload_cells(&ctx.device, &ctx.queue, &packed);
        r.upload_material_overrides(&ctx.device, &ctx.queue, &reg);
        r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);

        let frame = reg.build_gpu_frame(
            &world,
            &[
                MeshPlacement {
                    mesh_id: "light_patch",
                    pose: Pose::new(room.at(0, 1), 0.10, 0.5, 0.0),
                    z_offset: 1.0 - patch_half,
                    ..Default::default()
                },
                MeshPlacement {
                    mesh_id,
                    pose: Pose::new(room.at(1, 1), 0.55, 0.5, 0.0),
                    z_offset: 0.70,
                    ..Default::default()
                },
            ],
        );

        let frames = 48u32;
        let mut lum_sum = Vec::new();
        let mut max_pre_lum = 0.0f32;
        let mut g_samples = Vec::new();
        let mut rw = 0u32;
        let mut rh = 0u32;
        for f_idx in 0..frames {
            let scene = FrameScene {
                world: Some(&world),
                camera: cam,
                meshes: Some(&frame),
                sky: world.meta.sky,
                fog_density: 0.0,
                post,
                reset_history: f_idx == 0,
                ..FrameScene::default()
            };
            let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
            let lin = read_resolved_linear(&ctx, &r);
            if f_idx == 0 {
                let (w, h) = r.render_size();
                rw = w;
                rh = h;
                lum_sum = vec![0.0f64; lin.len()];
                g_samples = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer").samples;
            }
            for (acc, px) in lum_sum.iter_mut().zip(&lin) {
                assert!(px.iter().all(|v| v.is_finite() && *v >= 0.0), "non-finite on {mesh_id}: {px:?}");
                let l = luma([px[0], px[1], px[2]]);
                max_pre_lum = max_pre_lum.max(l);
                *acc += f64::from(l);
            }
        }

        // Partition sphere pixels by screen distance from the sphere centroid:
        // inner core (r <= 4 px) vs outer ring (7 px <= r <= 12 px).
        let mut sx = 0u64;
        let mut sy = 0u64;
        let mut sc = 0u64;
        for y in 0..rh {
            for x in 0..rw {
                let gs = g_samples[(y * rw + x) as usize];
                if gs.surf == GBufferSample::SURF_MESH && gs.cell == room.at(1, 1) {
                    sx += u64::from(x);
                    sy += u64::from(y);
                    sc += 1;
                }
            }
        }
        assert!(sc >= 120, "{mesh_id}: too few sphere pixels ({sc})");
        let cx = sx as f32 / sc as f32;
        let cy = sy as f32 / sc as f32;

        let mut core_sum = 0.0f64;
        let mut core_cnt = 0usize;
        let mut ring_sum = 0.0f64;
        let mut ring_cnt = 0usize;
        for y in 0..rh {
            for x in 0..rw {
                let idx = (y * rw + x) as usize;
                let gs = g_samples[idx];
                if gs.surf == GBufferSample::SURF_MESH && gs.cell == room.at(1, 1) {
                    let dx = x as f32 - cx;
                    let dy = y as f32 - cy;
                    let dist = (dx * dx + dy * dy).sqrt();
                    let l = lum_sum[idx] / (f64::from(frames) * f64::from(p_exp));
                    if dist <= 3.0 {
                        core_sum += l;
                        core_cnt += 1;
                    } else if (6.0..=11.0).contains(&dist) {
                        ring_sum += l;
                        ring_cnt += 1;
                    }
                }
            }
        }
        assert!(core_cnt >= 16 && ring_cnt >= 40, "{mesh_id}: core={core_cnt}, ring={ring_cnt}");
        ((core_sum / core_cnt as f64) as f32, (ring_sum / ring_cnt as f64) as f32, max_pre_lum)
    };

    let (core_01, ring_01, max_01) = measure_sphere("sph_sharp");
    let (core_45, ring_45, max_45) = measure_sphere("sph_rough");
    let spread_01 = ring_01 / core_01.max(1.0e-5);
    let spread_45 = ring_45 / core_45.max(1.0e-5);
    eprintln!(
        "R31 lobe: rough=0.10 (core={core_01:.2}, ring={ring_01:.2}, spread={spread_01:.3}, max_pre={max_01:.3}); \
         rough=0.45 (core={core_45:.2}, ring={ring_45:.2}, spread={spread_45:.3}, max_pre={max_45:.3})"
    );

    assert!(core_01 > 50.0, "sharp glossy sphere missed reflection highlight: core={core_01:.2}");
    assert!(
        core_01 > core_45 * 2.0,
        "expected sharper peak at rough=0.10 than 0.45: core_01={core_01:.2}, core_45={core_45:.2}"
    );
    assert!(
        spread_45 > spread_01 * 2.0,
        "expected wider reflection lobe at rough=0.45 than 0.10: spread_01={spread_01:.3}, spread_45={spread_45:.3}"
    );
    // Firefly clamp ceiling in light_phys_brdf.wgsl is 64 * PRE_EXPOSED_GREY ~= 6.67 per sample.
    assert!(max_01 <= 10.0, "firefly spike on rough=0.10: max_pre={max_01:.3}");
    assert!(max_45 <= 10.0, "firefly spike on rough=0.45: max_pre={max_45:.3}");
}

/// Test 3: Sampled ceiling-panel emitter split at `EMITTER_SPEC_SPLIT = 0.2`.
/// - `rough = 0.08 (< 0.2)`: direct local-light specular is skipped (`Low ~= 0`), while `JOB_REFLECT`
///   includes the panel's emission so `High` reflects the crisp ceiling panel.
/// - `rough = 0.40 (>= 0.2)`: direct local-light GGX handles the panel (`Low > 0`), and `JOB_REFLECT`
///   excludes the sampled panel emission (`High ~= Low`, zero double count).
#[test]
fn sampled_emitter_split_no_double_count() {
    let Some(ctx) = physical_context_or_skip("sampled_emitter_split_no_double_count") else {
        return;
    };

    let mut b = WorldBuilder::new();
    let room = b.euclidean_room(3, 3, 0.0, 1.5, MAT_BLACK, MAT_BLACK, mat::CEIL_TILE, false, 0);
    let mid = room.at(1, 1);
    b.cell_mut(mid).light = Light::On;
    let world = b.finish(LevelMeta {
        name: "r31_emitter_split".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky: SkySettings { enabled: false, ..SkySettings::default() },
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let baked = bake(&world, &BakeConfig::default());
    let packed = pack_cells(&world, &baked);

    let mut reg = AssetRegistry::empty();
    reg.set_material_override(MAT_BLACK, flat_override(0, 255)).expect("black ov");
    reg.add_mesh(build_metal_plate("plate_smooth", 0.45, 0.08), false).expect("smooth plate");
    reg.add_mesh(build_metal_plate("plate_glossy", 0.45, 0.40), false).expect("glossy plate");

    let ev100 = 8.0;
    let p_exp = ev100_to_exposure(ev100);
    let post = manual_exposure(ev100);
    // Camera at (0.44, 0.50, 0.65) looking down at (0.50, 0.50, 0.04): dx = +0.06, dz = -0.61 ->
    // mirror hits z = 1.50 at x = 0.50 + 0.06 * (1.46 / 0.61) = 0.644 (inside panel x in [0.24, 0.76]).
    let cam =
        Camera { cell: mid, pos: [0.44, 0.50, 0.65], yaw: 0.0, pitch: (-0.61f32).atan2(0.06), ..Camera::default() };

    let measure_plate_spec = |mesh_id: &str, quality: RayQuality| -> f32 {
        let mut r = renderer_for(&ctx, phys_cfg(quality));
        r.set_probe_updates(false);
        r.upload_cells(&ctx.device, &ctx.queue, &packed);
        r.upload_material_overrides(&ctx.device, &ctx.queue, &reg);
        r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);

        let frame = reg.build_gpu_frame(
            &world,
            &[MeshPlacement { mesh_id, pose: Pose::new(mid, 0.5, 0.5, 0.0), ..Default::default() }],
        );

        let frames = 48u32;
        let mut spec_sum = Vec::new();
        let mut g_samples = Vec::new();
        let mut rw = 0u32;
        let mut rh = 0u32;
        for f_idx in 0..frames {
            let scene = FrameScene {
                world: Some(&world),
                camera: cam,
                meshes: Some(&frame),
                sky: world.meta.sky,
                fog_density: 0.0,
                post,
                reset_history: f_idx == 0,
                ..FrameScene::default()
            };
            let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
            let lt = read_light_targets(&ctx, &r);
            if f_idx == 0 {
                rw = lt.width;
                rh = lt.height;
                spec_sum = vec![0.0f64; lt.spec.len()];
                g_samples = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer").samples;
            }
            for (acc, px) in spec_sum.iter_mut().zip(&lt.spec) {
                *acc += f64::from(luma([px[0], px[1], px[2]]));
            }
        }
        let mut total = 0.0f64;
        let mut cnt = 0usize;
        for y in (rh / 2 - 8)..(rh / 2 + 8) {
            for x in (rw / 2 - 8)..(rw / 2 + 8) {
                let idx = (y * rw + x) as usize;
                let gs = g_samples[idx];
                if gs.surf == GBufferSample::SURF_MESH && gs.cell == mid {
                    total += spec_sum[idx] / (f64::from(frames) * f64::from(p_exp));
                    cnt += 1;
                }
            }
        }
        assert!(cnt >= 100, "{mesh_id} ({quality:?}): too few plate pixels ({cnt})");
        (total / cnt as f64) as f32
    };

    let smooth_low = measure_plate_spec("plate_smooth", RayQuality::Low);
    let smooth_high = measure_plate_spec("plate_smooth", RayQuality::High);
    let glossy_low = measure_plate_spec("plate_glossy", RayQuality::Low);
    let glossy_high = measure_plate_spec("plate_glossy", RayQuality::High);

    eprintln!(
        "R31 emitter split: rough=0.08 (Low={smooth_low:.2}, High={smooth_high:.2}); \
         rough=0.40 (Low={glossy_low:.2}, High={glossy_high:.2})"
    );

    // rough = 0.08 (< 0.2): Low skips direct panel spec; High reflects panel emission via slot A.
    assert!(smooth_high > 500.0, "smooth mirror plate missed ceiling panel in slot A: {smooth_high:.2}");
    assert!(
        smooth_low < smooth_high * 0.02,
        "rough=0.08 should exclude direct panel spec at Low: low={smooth_low:.2} vs high={smooth_high:.2}"
    );

    // rough = 0.40 (>= 0.2): Low gets direct GGX panel spec; High excludes panel in slot A so High ~= Low.
    assert!(glossy_low > 30.0, "rough=0.40 direct GGX panel spec too dim at Low: {glossy_low:.2}");
    let rel = (glossy_high - glossy_low).abs() / glossy_low;
    assert!(
        rel <= 0.12,
        "rough=0.40 double-counted ceiling panel between direct and slot A: low={glossy_low:.2}, high={glossy_high:.2}, rel={rel:.4}"
    );
}
