//! R35 tests: automatic extraction of emissive mesh placements into fitted physical area lights
//! (`Rect`, `Disc`, `Sphere`), `INST_FLAG_SAMPLED_EMITTER` single-counting across High RIS and
//! Ultra GI, real shadows cast by intervening geometry, and zero impact on stylised mode.

use manifold_assets::bvh::RayMask;
use manifold_assets::starter::{MeshMaterialKeys, MeshPlacement, apply_material_keys};
use manifold_assets::{
    AssetRegistry, AtlasImage, CoordSpace, EmissiveLightShape, INST_FLAG_SAMPLED_EMITTER, MaterialOverride, MeshAsset,
    MeshImportOptions, MeshMaterial, MeshNode, MeshOrigin, NO_MESH_TEX, PartBuilder,
};
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{GeometryMode, LevelMeta, Pose, SkySettings};
use manifold_render::test_support::{
    manual_exposure, physical_context_or_skip, read_resolved_linear, rel_error, renderer_for,
};
use manifold_render::{
    Denoise, FrameScene, RayQuality, RenderConfig, STYL_TO_NITS, ShadingModel, UpscaleMode, ev100_to_exposure,
};

const FLOOR_MAT: u8 = 201;
const DARK_MAT: u8 = 202;

fn neutral_matte_override(albedo_byte: u8) -> MaterialOverride {
    let alb = AtlasImage { width: 4, height: 4, rgba: [albedo_byte, albedo_byte, albedo_byte, 255].repeat(16) };
    let orm = AtlasImage { width: 4, height: 4, rgba: [255, 255, 0, 255].repeat(16) };
    let mut ov = MaterialOverride::new(alb);
    ov.orm = Some(orm);
    ov
}

fn region_mean_rgb(pixels: &[[f32; 4]], w: u32, x0: u32, y0: u32, rw: u32, rh: u32) -> [f32; 3] {
    let mut sum = [0.0f64; 3];
    let n = f64::from(rw * rh);
    for y in y0..(y0 + rh) {
        for x in x0..(x0 + rw) {
            let p = pixels[(y * w + x) as usize];
            sum[0] += f64::from(p[0]);
            sum[1] += f64::from(p[1]);
            sum[2] += f64::from(p[2]);
        }
    }
    [(sum[0] / n) as f32, (sum[1] / n) as f32, (sum[2] / n) as f32]
}

fn luma(rgb: [f32; 3]) -> f32 {
    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
}

fn authored_unit_options() -> MeshImportOptions {
    MeshImportOptions { origin: MeshOrigin::Authored, ..MeshImportOptions::scale(1.0) }
}

/// Build an exact-cell-sized one-sided emissive quad lying in the XZ plane facing `-Y`
/// (with optional dark bezel/back box behind it to mimic a real fixture housing).
fn build_wall_fixture(id: &str, width: f32, height: f32, emit: [f32; 3], sampled_emitter: bool) -> MeshAsset {
    let mut pb_emit = PartBuilder::new(0);
    pb_emit.set_texture(NO_MESH_TEX);
    pb_emit.set_metallic(0.0);
    let hw = width * 0.5;
    let hh = height * 0.5;
    // Quad facing -Y at y = 0, centred on (0, 0, 0).
    pb_emit.add_quad(
        [[-hw, 0.0, -hh], [hw, 0.0, -hh], [hw, 0.0, hh], [-hw, 0.0, hh]],
        [0.0, -1.0, 0.0],
        [1.0, 1.0, 1.0, 1.0],
        0.9,
        0.0,
    );
    let mut emit_part = pb_emit.finish();
    emit_part.surface.material = 1;

    // Non-emissive dark housing behind the glowing face (`y = 0.002 .. 0.04`).
    let mut pb_body = PartBuilder::new(0);
    pb_body.set_texture(NO_MESH_TEX);
    pb_body.set_metallic(0.0);
    pb_body.add_box([-hw, 0.002, -hh], [hw, 0.04, hh], [0.05, 0.05, 0.05, 1.0], 0.9, 0.0);
    let body_part = pb_body.finish();

    let mat = MeshMaterial {
        name: "fixture_emit".into(),
        emissive: emit,
        roughness: 0.9,
        metallic: 0.0,
        sampled_emitter,
        ..MeshMaterial::default()
    };
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish_full_with_options(
        id,
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![emit_part, body_part],
        Vec::new(),
        Vec::new(),
        authored_unit_options(),
    )
    .with_materials(vec![mat])
}

/// Build an exact-cell-sized one-sided emissive horizontal ceiling panel facing `-Z`.
fn build_ceiling_panel(id: &str, width: f32, depth: f32, emit: [f32; 3]) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.set_texture(NO_MESH_TEX);
    pb.set_metallic(0.0);
    let hw = width * 0.5;
    let hd = depth * 0.5;
    pb.add_quad(
        [[-hw, -hd, 0.0], [-hw, hd, 0.0], [hw, hd, 0.0], [hw, -hd, 0.0]],
        [0.0, 0.0, -1.0],
        [1.0, 1.0, 1.0, 1.0],
        0.9,
        0.0,
    );
    let mut part = pb.finish();
    part.surface.material = 1;
    let mat = MeshMaterial {
        name: "panel_emit".into(),
        emissive: emit,
        roughness: 0.9,
        metallic: 0.0,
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
        authored_unit_options(),
    )
    .with_materials(vec![mat])
}

/// Build an exact-cell-sized circular emissive disc facing `-Z`.
fn build_emissive_disc(id: &str, radius: f32, emit: [f32; 3]) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.set_texture(NO_MESH_TEX);
    pb.set_metallic(0.0);
    let segs = 24usize;
    for i in 0..segs {
        let a0 = (i as f32 / segs as f32) * std::f32::consts::TAU;
        let a1 = ((i + 1) as f32 / segs as f32) * std::f32::consts::TAU;
        let p0 = [0.0, 0.0, 0.0];
        let p1 = [radius * a1.cos(), radius * a1.sin(), 0.0];
        let p2 = [radius * a0.cos(), radius * a0.sin(), 0.0];
        pb.add_tri([p0, p1, p2], [0.0, 0.0, -1.0], [1.0, 1.0, 1.0, 1.0], 0.9, 0.0);
    }
    let mut part = pb.finish();
    part.surface.material = 1;
    let mat = MeshMaterial {
        name: "disc_emit".into(),
        emissive: emit,
        roughness: 0.9,
        metallic: 0.0,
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
        authored_unit_options(),
    )
    .with_materials(vec![mat])
}

/// Build a glowing 3D sphere of radius `radius` centred at `(0, 0, radius)`.
fn build_emissive_orb(id: &str, radius: f32, emit: [f32; 3]) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.set_texture(NO_MESH_TEX);
    pb.set_metallic(0.0);
    pb.add_uv_sphere([0.0, 0.0, radius], radius, 12, 8, [1.0, 1.0, 1.0, 1.0], 0.9, 0.0);
    let mut part = pb.finish();
    part.surface.material = 1;
    let mat = MeshMaterial {
        name: "orb_emit".into(),
        emissive: emit,
        roughness: 0.9,
        metallic: 0.0,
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
        authored_unit_options(),
    )
    .with_materials(vec![mat])
}

/// Build an exact-cell-sized opaque non-emissive box standing on `z = 0..sz`.
fn build_opaque_box(id: &str, sx: f32, sy: f32, sz: f32) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.set_texture(NO_MESH_TEX);
    pb.set_metallic(0.0);
    pb.add_box([-sx * 0.5, -sy * 0.5, 0.0], [sx * 0.5, sy * 0.5, sz], [0.08, 0.08, 0.08, 1.0], 0.9, 0.0);
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish_full_with_options(
        id,
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        Vec::new(),
        Vec::new(),
        authored_unit_options(),
    )
}

/// Test 1 (CPU): automatic shape fitting (`Rect`, `Disc`, `Sphere`), exact luminous-flux
/// conservation, luminance threshold (`50 cd/m2`) vs explicit `sampled_emitter` opt-in,
/// `INST_FLAG_SAMPLED_EMITTER` stamping across instance-cache reuse, and `RayMask::SHADOW_ONLY` skip.
#[test]
fn emissive_mesh_extraction_fits_rect_disc_sphere_and_respects_threshold() {
    let mut wb = WorldBuilder::new();
    let room = wb.euclidean_room(2, 2, 0.0, 2.5, mat::PLASTER, mat::PLASTER, mat::CEIL_TILE, false, 0);
    let world = wb.finish(LevelMeta {
        geometry_mode: GeometryMode::Euclidean,
        sky: SkySettings { enabled: false, ..SkySettings::default() },
        ..LevelMeta::default()
    });
    let c0 = room.at(0, 0);

    let mut reg = AssetRegistry::empty();
    reg.add_mesh(build_wall_fixture("rect_panel", 0.6, 0.4, [2.0, 1.5, 1.0], false), false).unwrap();
    reg.add_mesh(build_emissive_disc("disc_lamp", 0.25, [1.0, 1.0, 1.0]), false).unwrap();
    reg.add_mesh(build_emissive_orb("orb_lamp", 0.15, [1.5, 0.8, 0.2]), false).unwrap();
    // Dim emission: 0.02 * 614.4 = 12.29 cd/m2 (< 50 cd/m2 threshold) -> ignored unless opted in.
    reg.add_mesh(build_wall_fixture("dim_default", 0.5, 0.5, [0.02, 0.02, 0.02], false), false).unwrap();
    let mut dim_optin = build_wall_fixture("dim_optin", 0.5, 0.5, [0.02, 0.02, 0.02], false);
    let warns = apply_material_keys(
        &mut dim_optin,
        &[MeshMaterialKeys { name: "fixture_emit".into(), sampled_emitter: Some(true), ..Default::default() }],
    );
    assert!(warns.is_empty(), "unexpected manifest key warning: {warns:?}");
    reg.add_mesh(dim_optin, false).unwrap();
    reg.add_mesh(build_opaque_box("plain_box", 0.2, 0.2, 0.4), false).unwrap();

    let placements = [
        MeshPlacement {
            mesh_id: "rect_panel",
            pose: Pose::new(c0, 0.5, 0.9, 0.0),
            z_offset: 1.0,
            ..Default::default()
        },
        MeshPlacement { mesh_id: "disc_lamp", pose: Pose::new(c0, 0.5, 0.5, 0.0), z_offset: 2.2, ..Default::default() },
        MeshPlacement { mesh_id: "orb_lamp", pose: Pose::new(c0, 0.3, 0.3, 0.0), z_offset: 0.8, ..Default::default() },
        MeshPlacement {
            mesh_id: "dim_default",
            pose: Pose::new(c0, 0.8, 0.8, 0.0),
            z_offset: 1.0,
            ..Default::default()
        },
        MeshPlacement { mesh_id: "dim_optin", pose: Pose::new(c0, 0.2, 0.8, 0.0), z_offset: 1.0, ..Default::default() },
        MeshPlacement { mesh_id: "plain_box", pose: Pose::new(c0, 0.5, 0.5, 0.0), z_offset: 0.0, ..Default::default() },
        // Shadow-only proxy of a bright fixture must NOT emit light or carry SAMPLED_EMITTER.
        MeshPlacement {
            mesh_id: "rect_panel",
            pose: Pose::new(c0, 0.5, 0.5, 0.0),
            z_offset: 1.0,
            ray_mask: RayMask::SHADOW_ONLY,
            ..Default::default()
        },
    ];

    // Run twice to exercise both fresh placement and InstanceCache reuse.
    for pass in 0..2 {
        let frame = reg.build_gpu_frame(&world, &placements);
        assert_eq!(
            frame.emissive_lights.len(),
            4,
            "pass {pass}: expected 4 extracted area lights (rect, disc, orb, opt-in)"
        );

        let rect = &frame.emissive_lights[0];
        assert_eq!(rect.shape, EmissiveLightShape::Rect);
        assert!(!rect.two_sided);
        assert!(rect.normal[1] < -0.99, "rect normal should face -Y, got {:?}", rect.normal);
        assert!((rect.pos[1] - (0.9 - 0.005)).abs() < 1.0e-3, "rect face offset pos={:?}", rect.pos);
        assert!((rect.half_size[0] - 0.3).abs() < 1.0e-3 && (rect.half_size[1] - 0.2).abs() < 1.0e-3);
        let expected_rect_flux = std::f32::consts::PI * (0.6 * 0.4 * 4.0) * (2.0 * STYL_TO_NITS);
        assert!(
            rel_error(rect.lumens, expected_rect_flux) < 1.0e-3,
            "rect lumens={} expected={expected_rect_flux}",
            rect.lumens
        );
        assert!(
            rel_error(rect.color[0], 1.0) < 1e-4
                && rel_error(rect.color[1], 0.75) < 1e-4
                && rel_error(rect.color[2], 0.5) < 1e-4
        );

        let disc = &frame.emissive_lights[1];
        assert_eq!(disc.shape, EmissiveLightShape::Disc);
        assert!((disc.half_size[0] - 0.25).abs() < 0.02, "disc radius={:?}", disc.half_size);
        assert!(disc.normal[2] < -0.99, "disc normal={:?}", disc.normal);

        let orb = &frame.emissive_lights[2];
        assert_eq!(orb.shape, EmissiveLightShape::Sphere);
        assert!((orb.half_size[0] - 0.15).abs() < 0.01, "orb radius={:?}", orb.half_size);

        let optin = &frame.emissive_lights[3];
        assert_eq!(optin.shape, EmissiveLightShape::Rect);
        let expected_dim_flux = std::f32::consts::PI * (0.5 * 0.5 * 4.0) * (0.02 * STYL_TO_NITS);
        assert!(rel_error(optin.lumens, expected_dim_flux) < 1.0e-3);

        // Verify INST_FLAG_SAMPLED_EMITTER matches exactly the 4 emitted placements.
        let mut by_mesh: std::collections::HashMap<u32, (usize, usize)> = std::collections::HashMap::new();
        for inst in &frame.instances {
            let e = by_mesh.entry(inst.meta[0]).or_default();
            e.0 += 1;
            if (inst.meta[2] & INST_FLAG_SAMPLED_EMITTER) != 0 {
                e.1 += 1;
            }
        }
        // dim_default (id 3) and plain_box (id 5) must have 0 flagged instances.
        assert_eq!(by_mesh[&3].1, 0, "pass {pass}: dim_default must not be flagged SAMPLED_EMITTER");
        assert_eq!(by_mesh[&5].1, 0, "pass {pass}: plain_box must not be flagged SAMPLED_EMITTER");
        // disc_lamp (1), orb_lamp (2), dim_optin (4) must have all instances flagged.
        assert_eq!(by_mesh[&1].1, by_mesh[&1].0);
        assert_eq!(by_mesh[&2].1, by_mesh[&2].0);
        assert_eq!(by_mesh[&4].1, by_mesh[&4].0);
    }
}

/// Test 2 (GPU): an emissive wall fixture mesh lights a completely dark room via RIS `JOB_LIGHT0`
/// at `RayQuality::High`, and an intervening opaque pillar casts a crisp shadow on the floor.
#[test]
fn emissive_fixture_lights_dark_room_with_real_pillar_shadow() {
    let Some(ctx) = physical_context_or_skip("r35_emissive_fixture_shadow") else { return };

    let mut wb = WorldBuilder::new();
    let room = wb.euclidean_room(3, 3, 0.0, 2.2, FLOOR_MAT, DARK_MAT, DARK_MAT, false, 0);
    let world = wb.finish(LevelMeta {
        geometry_mode: GeometryMode::Euclidean,
        sky: SkySettings { enabled: false, ..SkySettings::default() },
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let packed = pack_cells(&world, &LightBake::flat(world.len(), 0.0));

    let mut reg = AssetRegistry::empty();
    reg.set_material_override(FLOOR_MAT, neutral_matte_override(190)).unwrap();
    reg.set_material_override(DARK_MAT, neutral_matte_override(35)).unwrap();
    reg.add_mesh(build_wall_fixture("glow_fixture", 0.55, 0.45, [6.0, 5.4, 4.2], false), false).unwrap();
    reg.add_mesh(build_opaque_box("pillar", 0.28, 0.16, 1.5), false).unwrap();

    let ev100 = 7.0;
    let cam = Camera {
        cell: room.at(1, 0),
        pos: [0.5, 0.25, 1.25],
        yaw: std::f32::consts::FRAC_PI_2,
        pitch: -0.62,
        fov_y: 62.0_f32.to_radians(),
        ..Camera::default()
    };

    let render_case = |placements: &[MeshPlacement<'_>]| -> Vec<[f32; 4]> {
        let mut r = renderer_for(
            &ctx,
            RenderConfig {
                shading: ShadingModel::Physical,
                quality: RayQuality::High,
                denoise: Denoise::Raw,
                upscale_mode: UpscaleMode::Bilinear,
                output_size: (128, 128),
                ..RenderConfig::default()
            },
        );
        r.upload_cells(&ctx.device, &ctx.queue, &packed);
        r.sync_material_overrides(&ctx.device, &ctx.queue, &reg);
        r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);
        let frame = reg.build_gpu_frame(&world, placements);
        let frames = 24u32;
        let mut acc = vec![[0.0f64; 4]; 128 * 128];
        for f in 0..frames {
            let scene = FrameScene {
                world: Some(&world),
                camera: cam,
                meshes: Some(&frame),
                sky: SkySettings { enabled: false, ..SkySettings::default() },
                fog_density: 0.0,
                post: manual_exposure(ev100),
                reset_history: f == 0,
                ..FrameScene::default()
            };
            let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
            let lin = read_resolved_linear(&ctx, &r);
            for (dst, src) in acc.iter_mut().zip(&lin) {
                for ch in 0..4 {
                    dst[ch] += f64::from(src[ch]);
                }
            }
        }
        let inv = 1.0 / f64::from(frames);
        acc.into_iter().map(|v| [(v[0] * inv) as f32, (v[1] * inv) as f32, (v[2] * inv) as f32, 1.0]).collect()
    };

    let fixture_p = MeshPlacement {
        mesh_id: "glow_fixture",
        pose: Pose::new(room.at(1, 2), 0.5, 0.90, 0.0),
        z_offset: 1.05,
        ..Default::default()
    };
    let pillar_p = MeshPlacement {
        mesh_id: "pillar",
        pose: Pose::new(room.at(1, 1), 0.5, 0.72, 0.0),
        z_offset: 0.0,
        ..Default::default()
    };

    let dark_img = render_case(&[]);
    let lit_img = render_case(std::slice::from_ref(&fixture_p));
    let shad_img = render_case(&[fixture_p, pillar_p]);

    // Floor center (behind the pillar in shadow) vs floor flanks (unoccluded).
    let dark_c = luma(region_mean_rgb(&dark_img, 128, 54, 96, 20, 16));
    let lit_c = luma(region_mean_rgb(&lit_img, 128, 54, 96, 20, 16));
    let shad_c = luma(region_mean_rgb(&shad_img, 128, 54, 96, 20, 16));
    let shad_left = luma(region_mean_rgb(&shad_img, 128, 12, 96, 20, 16));
    let shad_right = luma(region_mean_rgb(&shad_img, 128, 96, 96, 20, 16));
    let shad_flank = 0.5 * (shad_left + shad_right);

    eprintln!(
        "R35 fixture shadow: dark={dark_c:.5}, lit_center={lit_c:.5}, behind_pillar={shad_c:.5}, flank={shad_flank:.5}"
    );
    assert!(dark_c < 1.0e-4, "dark control room should be black, got {dark_c}");
    assert!(lit_c > 0.05, "emissive wall fixture failed to illuminate floor: lit={lit_c}");
    assert!(shad_flank > 0.03, "unoccluded flanks beside pillar should stay lit: flank={shad_flank}");
    assert!(
        shad_c < 0.25 * lit_c && shad_c < 0.35 * shad_flank,
        "pillar did not shadow emissive fixture: behind_pillar={shad_c:.5}, lit_center={lit_c:.5}, flank={shad_flank:.5}"
    );
}

/// Test 3 (GPU): single-counting verification across `RayQuality::High` (RIS) and
/// `RayQuality::Ultra` (RIS + 1-spp GI). In a black-walled room with a large overhead emissive
/// panel mesh, `INST_FLAG_SAMPLED_EMITTER` prevents Ultra GI from double-counting the panel,
/// while stripping that flag produces ~2x double-counted floor radiance.
#[test]
fn emissive_mesh_is_single_counted_across_high_ris_and_ultra_gi() {
    let Some(ctx) = physical_context_or_skip("r35_single_counting") else { return };

    let mut wb = WorldBuilder::new();
    let room = wb.euclidean_room(1, 1, 0.0, 2.0, FLOOR_MAT, DARK_MAT, DARK_MAT, false, 0);
    let c0 = room.at(0, 0);
    let world = wb.finish(LevelMeta {
        geometry_mode: GeometryMode::Euclidean,
        sky: SkySettings { enabled: false, ..SkySettings::default() },
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let packed = pack_cells(&world, &LightBake::flat(world.len(), 0.0));

    let mut reg = AssetRegistry::empty();
    // Neutral matte floor (~0.5 linear albedo) and near-black walls/ceiling so multi-bounce GI is ~0.
    reg.set_material_override(FLOOR_MAT, neutral_matte_override(188)).unwrap();
    reg.set_material_override(DARK_MAT, neutral_matte_override(5)).unwrap();
    let panel_w = 0.85f32;
    let panel_d = 0.85f32;
    let emit = [4.0f32, 4.0, 4.0];
    reg.add_mesh(build_ceiling_panel("big_panel", panel_w, panel_d, emit), false).unwrap();

    let ev100 = 9.0;
    let p_exp = ev100_to_exposure(ev100);
    let cam = Camera {
        cell: c0,
        pos: [0.5, 0.12, 0.72],
        yaw: std::f32::consts::FRAC_PI_2,
        pitch: -0.95,
        fov_y: 58.0_f32.to_radians(),
        ..Camera::default()
    };

    let placement = MeshPlacement {
        mesh_id: "big_panel",
        pose: Pose::new(c0, 0.5, 0.5, 0.0),
        z_offset: 1.55,
        ..Default::default()
    };
    let frame_flagged = reg.build_gpu_frame(&world, &[placement]);
    assert_eq!(frame_flagged.emissive_lights.len(), 1);
    assert!(
        frame_flagged.instances.iter().all(|i| (i.meta[2] & INST_FLAG_SAMPLED_EMITTER) != 0),
        "emissive panel instance must carry INST_FLAG_SAMPLED_EMITTER"
    );

    // Control frame with the exact same emissive light but INST_FLAG_SAMPLED_EMITTER stripped.
    let mut frame_unflagged = frame_flagged.clone();
    for inst in &mut frame_unflagged.instances {
        inst.meta[2] &= !INST_FLAG_SAMPLED_EMITTER;
    }

    let render_floor = |quality: RayQuality, frame: &manifold_assets::MeshGpuFrame, n_frames: u32| -> f32 {
        let mut r = renderer_for(
            &ctx,
            RenderConfig {
                shading: ShadingModel::Physical,
                quality,
                denoise: Denoise::Raw,
                upscale_mode: UpscaleMode::Bilinear,
                output_size: (96, 96),
                ..RenderConfig::default()
            },
        );
        r.upload_cells(&ctx.device, &ctx.queue, &packed);
        r.sync_material_overrides(&ctx.device, &ctx.queue, &reg);
        r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);
        let mut acc = 0.0f64;
        for f in 0..n_frames {
            let scene = FrameScene {
                world: Some(&world),
                camera: cam,
                meshes: Some(frame),
                sky: SkySettings { enabled: false, ..SkySettings::default() },
                fog_density: 0.0,
                post: manual_exposure(ev100),
                reset_history: f == 0,
                ..FrameScene::default()
            };
            let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
            let lin = read_resolved_linear(&ctx, &r);
            acc += f64::from(luma(region_mean_rgb(&lin, 96, 36, 48, 24, 24)));
        }
        (acc / f64::from(n_frames)) as f32
    };

    let l_high = render_floor(RayQuality::High, &frame_flagged, 32);
    let l_ultra = render_floor(RayQuality::Ultra, &frame_flagged, 48);
    let l_ultra_double = render_floor(RayQuality::Ultra, &frame_unflagged, 48);

    // Sanity check approximate magnitude against point-approximated analytic floor radiance.
    let expected_approx = (0.50 / std::f32::consts::PI)
        * (emit[0] * STYL_TO_NITS * (panel_w * panel_d * 4.0) / (1.55 * 2.0 * 1.55 * 2.0))
        * p_exp;
    let ultra_to_high = l_ultra / l_high.max(1.0e-6);
    let double_to_high = l_ultra_double / l_high.max(1.0e-6);
    eprintln!(
        "R35 single-counting: High={l_high:.5}, Ultra(flagged)={l_ultra:.5} ({ultra_to_high:.3}x), \
         Ultra(unflagged)={l_ultra_double:.5} ({double_to_high:.3}x), analytic~{expected_approx:.5}"
    );
    assert!(l_high > 0.02, "High RIS floor too dark: {l_high}");
    assert!(
        (0.92..=1.10).contains(&ultra_to_high),
        "Ultra GI + High RIS must single-count the emissive mesh (expected ~1.0x, got {ultra_to_high:.3}x)"
    );
    assert!(
        double_to_high > 1.35,
        "control frame without INST_FLAG_SAMPLED_EMITTER should double-count at Ultra (got {double_to_high:.3}x)"
    );
}

/// Test 4 (GPU): stylised mode ignores extracted `emissive_lights` and `INST_FLAG_SAMPLED_EMITTER`,
/// staying bit-identical to a frame with both stripped.
#[test]
fn stylised_mode_ignores_emissive_mesh_lights() {
    let Some(ctx) = physical_context_or_skip("r35_stylised_untouched") else { return };

    let mut wb = WorldBuilder::new();
    let room = wb.euclidean_room(2, 2, 0.0, 2.2, mat::PLASTER, mat::BRICK, mat::CEIL_TILE, false, 0);
    let world = wb.finish(LevelMeta {
        geometry_mode: GeometryMode::Euclidean,
        sky: SkySettings { enabled: false, ..SkySettings::default() },
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let packed = pack_cells(&world, &LightBake::flat(world.len(), 0.0));

    let mut reg = AssetRegistry::empty();
    reg.add_mesh(build_wall_fixture("glow_fixture", 0.55, 0.45, [6.0, 5.4, 4.2], false), false).unwrap();

    let cam = Camera {
        cell: room.at(0, 0),
        pos: [0.5, 0.3, 1.1],
        yaw: std::f32::consts::FRAC_PI_2,
        pitch: -0.35,
        fov_y: 62.0_f32.to_radians(),
        ..Camera::default()
    };
    let placement = MeshPlacement {
        mesh_id: "glow_fixture",
        pose: Pose::new(room.at(0, 1), 0.5, 0.85, 0.0),
        z_offset: 1.0,
        ..Default::default()
    };

    let frame_with = reg.build_gpu_frame(&world, &[placement]);
    assert!(!frame_with.emissive_lights.is_empty());

    let mut frame_stripped = frame_with.clone();
    frame_stripped.emissive_lights.clear();
    for inst in &mut frame_stripped.instances {
        inst.meta[2] &= !INST_FLAG_SAMPLED_EMITTER;
    }

    let render_styl = |frame: &manifold_assets::MeshGpuFrame| -> Vec<u8> {
        let mut r = renderer_for(
            &ctx,
            RenderConfig {
                shading: ShadingModel::Stylised,
                quality: RayQuality::High,
                upscale_mode: UpscaleMode::Bilinear,
                output_size: (96, 96),
                ..RenderConfig::default()
            },
        );
        r.upload_cells(&ctx.device, &ctx.queue, &packed);
        r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);
        let scene = FrameScene {
            world: Some(&world),
            camera: cam,
            meshes: Some(frame),
            sky: SkySettings { enabled: false, ..SkySettings::default() },
            fog_density: 0.0,
            reset_history: true,
            ..FrameScene::default()
        };
        r.render_to_rgba8(&ctx.device, &ctx.queue, &scene).0
    };

    let a = render_styl(&frame_with);
    let b = render_styl(&frame_stripped);
    assert_eq!(
        a, b,
        "stylised mode output must be bit-identical regardless of emissive_lights or INST_FLAG_SAMPLED_EMITTER"
    );
}
