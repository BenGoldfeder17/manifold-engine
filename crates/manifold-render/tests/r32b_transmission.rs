//! GPU tests for R32b: thin glass transmission + front-face reflection, solid glass two-interface
//! Snell refraction + Beer-Lambert absorption, reactive glass aux mask, and backlit translucent foliage.

use manifold_assets::math::linear_to_srgb;
use manifold_assets::{
    AssetRegistry, AtlasImage, CoordSpace, MaterialOverride, MeshAsset, MeshImportOptions, MeshMaterial, MeshNode,
    MeshPlacement, NO_MESH_TEX, PartBuilder,
};
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{GeometryMode, LevelMeta, Pose, SkySettings};
use manifold_render::test_support::{
    manual_exposure, physical_context_or_skip, read_light_targets, read_resolved_linear, rel_error, render_frames,
    renderer_for,
};
use manifold_render::{
    DebugView, FrameScene, GBufferSample, QualityPreset, RayQuality, RenderConfig, STYL_TO_NITS, ShadingModel,
    UpscaleMode, ev100_to_exposure,
};
use std::f32::consts::PI;

const W: u32 = 160;
const H: u32 = 90;
const MAT_FLOOR: u8 = 200;
const MAT_WALL: u8 = 201;
const MAT_RED_WALL: u8 = 202;
const MAT_BLACK: u8 = 203;

const SURFACE_CLASS_THIN_GLASS: u32 = 1;
const SURFACE_CLASS_SOLID_GLASS: u32 = 2;
const SURFACE_CLASS_FOLIAGE: u32 = 4;
const AUX_FLAG_REACTIVE: u32 = 16;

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

fn srgb_byte(lin: f32) -> u8 {
    (linear_to_srgb(lin) * 255.0).round() as u8
}

fn rgb_override(lin: [f32; 3], rough: f32) -> MaterialOverride {
    let r = srgb_byte(lin[0]);
    let g = srgb_byte(lin[1]);
    let b = srgb_byte(lin[2]);
    let rb = (rough.clamp(0.0, 1.0) * 255.0).round() as u8;
    let alb = AtlasImage { width: 4, height: 4, rgba: [r, g, b, 255].repeat(16) };
    let orm = AtlasImage { width: 4, height: 4, rgba: [255, rb, 0, 255].repeat(16) };
    let mut ov = MaterialOverride::new(alb);
    ov.orm = Some(orm);
    ov
}

/// Unpack `aux.a` (bit 0 = direct_valid, bits 1..3 = surf_class, bit 4 = AUX_FLAG_REACTIVE).
fn unpack_aux_bits(a: f32) -> (bool, u32, u32) {
    let bits = a.round().max(0.0) as u32;
    ((bits & 1) != 0, (bits >> 1) & 7, bits & 0x7F0)
}

fn fresnel_dielectric_cpu(cos_i: f32, eta: f32) -> f32 {
    let ci = cos_i.clamp(0.0, 1.0);
    let sin2_t = eta * eta * (1.0 - ci * ci).max(0.0);
    if sin2_t >= 1.0 {
        return 1.0;
    }
    let ct = (1.0 - sin2_t).sqrt();
    let r_perp = (eta * ci - ct) / (eta * ci + ct);
    let r_par = (ci - eta * ct) / (ci + eta * ct);
    0.5 * (r_perp * r_perp + r_par * r_par)
}

/// Build a vertical thin glass pane at `x = 0`, `y in [-hy, hy]`, `z in [0, h]`, facing `-x`.
fn build_vertical_thin_glass(id: &str, hy: f32, h: f32, tint_lin: [f32; 3], transmission: f32, ior: f32) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.set_texture(NO_MESH_TEX);
    let col = [
        linear_to_srgb(tint_lin[0]),
        linear_to_srgb(tint_lin[1]),
        linear_to_srgb(tint_lin[2]),
        1.0,
    ];
    pb.add_quad([[0.0, -hy, 0.0], [0.0, hy, 0.0], [0.0, hy, h], [0.0, -hy, h]], [-1.0, 0.0, 0.0], col, 0.02, 0.0);
    let mut part = pb.finish();
    part.surface.material = 1;
    let mat_def = MeshMaterial {
        roughness: 0.02,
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

/// Build a solid refractive glass box spanning `x in [-dx/2, +dx/2]`, `y in [-hy, hy]`, `z in [0, h]`.
fn build_solid_glass_slab(
    id: &str,
    dx: f32,
    hy: f32,
    h: f32,
    ior: f32,
    att_col: [f32; 3],
    att_dist_m: f32,
) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.set_texture(NO_MESH_TEX);
    pb.add_box([-dx * 0.5, -hy, 0.0], [dx * 0.5, hy, h], [1.0, 1.0, 1.0, 1.0], 0.02, 0.0);
    let mut part = pb.finish();
    part.surface.material = 1;
    let mat_def = MeshMaterial {
        roughness: 0.02,
        metallic: 0.0,
        transmission: 1.0,
        ior,
        thickness: dx * 2.0, // metres (non-zero -> solid glass)
        attenuation_distance: att_dist_m,
        attenuation_color: att_col,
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

/// Build a vertical emissive backdrop panel at `x = 0`, `y in [-hy, hy]`, `z in [0, h]`.
fn build_emissive_backdrop(id: &str, hy: f32, h: f32, emissive: [f32; 3]) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.set_texture(NO_MESH_TEX);
    pb.add_quad(
        [[0.0, -hy, 0.0], [0.0, hy, 0.0], [0.0, hy, h], [0.0, -hy, h]],
        [-1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        1.0,
        0.0,
    );
    let mut part = pb.finish();
    part.surface.material = 1;
    let mat_def =
        MeshMaterial { roughness: 1.0, metallic: 0.0, emissive, double_sided: true, ..MeshMaterial::default() };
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

/// Build a split red/blue emissive backdrop (`y < 0` red, `y >= 0` blue) to test lateral refraction.
fn build_split_emissive_backdrop(id: &str, hy: f32, h: f32, strength: f32) -> MeshAsset {
    let mut pb_r = PartBuilder::new(0);
    pb_r.set_texture(NO_MESH_TEX);
    pb_r.add_quad(
        [[0.0, -hy, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, h], [0.0, -hy, h]],
        [-1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        1.0,
        0.0,
    );
    let mut part_r = pb_r.finish();
    part_r.surface.material = 1;

    let mut pb_b = PartBuilder::new(0);
    pb_b.set_texture(NO_MESH_TEX);
    pb_b.add_quad(
        [[0.0, 0.0, 0.0], [0.0, hy, 0.0], [0.0, hy, h], [0.0, 0.0, h]],
        [-1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        1.0,
        0.0,
    );
    let mut part_b = pb_b.finish();
    part_b.surface.material = 2;

    let mat_r = MeshMaterial {
        roughness: 1.0,
        metallic: 0.0,
        emissive: [strength, 0.0, 0.0],
        double_sided: true,
        ..MeshMaterial::default()
    };
    let mat_b = MeshMaterial {
        roughness: 1.0,
        metallic: 0.0,
        emissive: [0.0, 0.0, strength],
        double_sided: true,
        ..MeshMaterial::default()
    };
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish_full_with_options(
        id,
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![part_r, part_b],
        Vec::new(),
        Vec::new(),
        MeshImportOptions::scale(1.0).keep_origin(),
    )
    .with_materials(vec![mat_r, mat_b])
}

/// Build a vertical leaf card at `x = 0`, `y in [-hy, hy]`, `z in [0, h]`, facing `-x`.
fn build_leaf_card(id: &str, hy: f32, h: f32, base_lin: [f32; 3], translucency: f32) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.set_texture(NO_MESH_TEX);
    let col = [
        linear_to_srgb(base_lin[0]),
        linear_to_srgb(base_lin[1]),
        linear_to_srgb(base_lin[2]),
        1.0,
    ];
    pb.add_quad([[0.0, -hy, 0.0], [0.0, hy, 0.0], [0.0, hy, h], [0.0, -hy, h]], [-1.0, 0.0, 0.0], col, 0.65, 0.0);
    let mut part = pb.finish();
    part.surface.material = 1;
    let mat_def =
        MeshMaterial { roughness: 0.65, metallic: 0.0, double_sided: true, translucency, ..MeshMaterial::default() };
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

/// Test 1: Thin glass pane in front of a sunlit red wall transmits `(1 - F) * T` (within 5% of
/// analytic Fresnel), zeroes primary diffuse, sets `SURFACE_CLASS_THIN_GLASS | AUX_FLAG_REACTIVE`,
/// and adds front-face Fresnel reflection of objects behind the camera.
#[test]
fn thin_glass_transmits_wall_and_reflects_front_face() {
    let Some(ctx) = physical_context_or_skip("thin_glass_transmits_wall_and_reflects_front_face") else {
        return;
    };

    let mut wb = WorldBuilder::new();
    let room = wb.euclidean_room(3, 3, 0.0, 3.0, MAT_FLOOR, MAT_RED_WALL, mat::SKY, false, 0);
    // Sun shines from (-x, +z) high enough (60 deg elevation) to pass OVER the short glass pane
    // (top z = 1.25 at x = 1.30) and light the east red wall directly at z = 0.70, x = 2.94!
    // Check: at x = 2.94, z = 0.70 -> ray toward sun (-0.5, 0, 0.866) reaches x = 1.30 at
    // z = 0.70 + 1.64 * (0.866 / 0.5) = 3.54 > 1.25 (clears the pane completely!).
    let s_raw = [-0.5f32, 0.0, 0.866_025_4];
    let sky = SkySettings {
        enabled: true,
        zenith_color: [0.0; 3],
        horizon_color: [0.0; 3],
        sun_intensity: 0.0,
        sun_dir: s_raw,
        sun_color: [1.0, 1.0, 1.0],
        sun_illuminance_lux: 100_000.0,
        ..SkySettings::default()
    };
    let world = wb.finish(LevelMeta {
        name: "r32b_thin_glass".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky,
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let packed = pack_cells(&world, &LightBake::flat(world.len(), 0.0));

    let glass_t = 0.92f32;
    let glass_ior = 1.5f32;
    let front_emit = 5.0f32; // bright green wall behind camera for reflection check
    let mut reg = AssetRegistry::empty();
    reg.set_material_override(MAT_FLOOR, rgb_override([0.05, 0.05, 0.05], 1.0)).expect("floor");
    reg.set_material_override(MAT_RED_WALL, rgb_override([0.80, 0.12, 0.08], 1.0)).expect("wall");
    reg.add_mesh(build_vertical_thin_glass("thin_pane", 0.45, 0.90, [1.0, 1.0, 1.0], glass_t, glass_ior), false)
        .expect("pane");
    reg.add_mesh(build_emissive_backdrop("front_green", 1.2, 2.0, [0.0, front_emit, 0.0]), false)
        .expect("front backdrop");
    reg.add_mesh(build_emissive_backdrop("black_back", 1.2, 2.0, [0.0, 0.0, 0.0]), false).expect("black back");

    let cam = Camera { cell: room.at(0, 1), pos: [0.65, 0.50, 0.75], yaw: 0.0, pitch: 0.0, ..Camera::default() };
    let ev100 = 13.0;
    let p_exp = ev100_to_exposure(ev100);
    let post = manual_exposure(ev100);

    let measure_center = |placements: &[MeshPlacement<'_>], expect_glass: bool| -> [f32; 3] {
        let mut r = renderer_for(&ctx, phys_cfg(RayQuality::High));
        r.set_probe_updates(false);
        r.upload_cells(&ctx.device, &ctx.queue, &packed);
        r.upload_material_overrides(&ctx.device, &ctx.queue, &reg);
        r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);

        let frame = reg.build_gpu_frame(&world, placements);
        let _ = render_frames(&ctx, &mut r, 4, |reset| FrameScene {
            world: Some(&world),
            camera: cam,
            meshes: Some(&frame),
            sky,
            fog_density: 0.0,
            post,
            reset_history: reset,
            ..FrameScene::default()
        });
        let lin = read_resolved_linear(&ctx, &r);
        let lt = read_light_targets(&ctx, &r);
        let aux = lt.aux.as_ref().expect("aux");
        let g = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");
        let (rw, rh) = r.render_size();
        let mut sum = [0.0f64; 3];
        let mut cnt = 0usize;
        for y in (rh / 2 - 6)..(rh / 2 + 6) {
            for x in (rw / 2 - 6)..(rw / 2 + 6) {
                let idx = (y * rw + x) as usize;
                let gs = g.samples[idx];
                if expect_glass {
                    assert_eq!(gs.surf, GBufferSample::SURF_MESH, "expected glass mesh at ({x},{y})");
                    assert!(
                        luma([lt.diff[idx][0], lt.diff[idx][1], lt.diff[idx][2]]) < 1.0e-5,
                        "glass must have zero primary diffuse: {:?}",
                        lt.diff[idx]
                    );
                    let (_dv, cls, flags) = unpack_aux_bits(aux[idx][3]);
                    assert_eq!(cls, SURFACE_CLASS_THIN_GLASS, "expected SURFACE_CLASS_THIN_GLASS");
                    assert_ne!(flags & AUX_FLAG_REACTIVE, 0, "expected AUX_FLAG_REACTIVE on glass");
                }
                for ch in 0..3 {
                    sum[ch] += f64::from(lin[idx][ch]) / f64::from(p_exp);
                }
                cnt += 1;
            }
        }
        assert!(cnt >= 100);
        [
            (sum[0] / cnt as f64) as f32,
            (sum[1] / cnt as f64) as f32,
            (sum[2] / cnt as f64) as f32,
        ]
    };

    // 1. Direct unobstructed view of sunlit red wall (no glass).
    let wall_rgb = measure_center(&[], false);

    // 2. View through thin glass pane (dark behind camera -> pure transmitted wall).
    let pane_place = MeshPlacement {
        mesh_id: "thin_pane",
        pose: Pose::new(room.at(1, 1), 0.30, 0.50, 0.0),
        z_offset: 0.30,
        ..Default::default()
    };
    let trans_rgb = measure_center(std::slice::from_ref(&pane_place), true);

    // 3. Same pane with a bright green emissive wall behind the camera and a zero-albedo backing
    // behind the glass (so R35 area illumination from `front_green` does not bounce off the back
    // wall into transmission) -> isolates exact front-face Fresnel reflection.
    let front_place = MeshPlacement {
        mesh_id: "front_green",
        pose: Pose::new(room.at(0, 1), 0.12, 0.50, 0.0),
        z_offset: 0.05,
        ..Default::default()
    };
    let black_back_place = MeshPlacement {
        mesh_id: "black_back",
        pose: Pose::new(room.at(1, 1), 0.70, 0.50, 0.0),
        z_offset: 0.05,
        ..Default::default()
    };
    let refl_only = measure_center(&[pane_place, black_back_place, front_place], true);

    let f0 = fresnel_dielectric_cpu(1.0, 1.0 / glass_ior);
    let exp_trans = (1.0 - f0) * glass_t;
    // `shade_secondary` evaluates the sunlit red wall as Lambertian (`a_lin * kd * E * ndl / PI`);
    // direct view additionally includes the rough dielectric's white GGX lobe.
    let f_avg = 0.04 + 0.96 / 21.0;
    let kd = 1.0 - f_avg;
    let wall_a = [0.80f32, 0.12, 0.08];
    let wall_lambert = [
        100_000.0 * 0.5 / PI * kd * wall_a[0],
        100_000.0 * 0.5 / PI * kd * wall_a[1],
        100_000.0 * 0.5 / PI * kd * wall_a[2],
    ];
    let exp_refl_g = f0 * front_emit * STYL_TO_NITS;
    let got_refl_g = refl_only[1];

    eprintln!(
        "R32b thin glass: wall_direct={wall_rgb:?}, wall_lambert={wall_lambert:?}, trans={trans_rgb:?} \
         (ratios_vs_lambert={:?}, exp={exp_trans:.4}), front_refl_g={got_refl_g:.2} (exp={exp_refl_g:.2})",
        [
            trans_rgb[0] / wall_lambert[0],
            trans_rgb[1] / wall_lambert[1],
            trans_rgb[2] / wall_lambert[2],
        ],
    );

    assert!(wall_rgb[0] > 5000.0, "expected bright sunlit red wall, got {wall_rgb:?}");
    for ch in 0..3 {
        let ratio = trans_rgb[ch] / wall_lambert[ch];
        let err = rel_error(ratio, exp_trans);
        assert!(err <= 0.05, "thin glass ch {ch}: ratio={ratio:.4} vs exp={exp_trans:.4} (rel={err:.4})");
    }
    let refl_err = rel_error(got_refl_g, exp_refl_g);
    assert!(
        refl_err <= 0.08,
        "thin glass front-face Fresnel reflection mismatch: got={got_refl_g:.2}, exp={exp_refl_g:.2}, rel={refl_err:.4}"
    );
}

/// Test 2: Solid tinted glass slabs apply Beer-Lambert absorption proportional to thickness
/// (matching `exp(-sigma * d_m)` within 5%) and laterally refract a split red/blue wall via Snell's law.
#[test]
fn solid_glass_beer_lambert_and_refraction() {
    let Some(ctx) = physical_context_or_skip("solid_glass_beer_lambert_and_refraction") else {
        return;
    };

    let mut wb = WorldBuilder::new();
    let room = wb.euclidean_room(3, 3, 0.0, 2.5, MAT_BLACK, MAT_BLACK, MAT_BLACK, false, 0);
    let world = wb.finish(LevelMeta {
        name: "r32b_solid_glass".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky: SkySettings { enabled: false, ..SkySettings::default() },
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let packed = pack_cells(&world, &LightBake::flat(world.len(), 0.0));

    let ior = 1.5f32;
    let att_col = [0.55f32, 0.90, 0.70];
    let att_dist = 0.25f32; // metres
    let d1_cells = 0.08f32; // 0.16 m
    let d2_cells = 0.28f32; // 0.56 m
    let wall_emit = 1.0f32;

    let mut reg = AssetRegistry::empty();
    reg.set_material_override(MAT_BLACK, rgb_override([0.0, 0.0, 0.0], 1.0)).expect("black");
    reg.add_mesh(build_emissive_backdrop("white_wall", 1.3, 2.2, [wall_emit; 3]), false).expect("white wall");
    reg.add_mesh(build_split_emissive_backdrop("split_wall", 1.3, 2.2, wall_emit), false).expect("split wall");
    reg.add_mesh(build_solid_glass_slab("slab_thin", d1_cells, 0.55, 1.20, ior, att_col, att_dist), false)
        .expect("thin slab");
    reg.add_mesh(build_solid_glass_slab("slab_thick", d2_cells, 0.55, 1.20, ior, att_col, att_dist), false)
        .expect("thick slab");
    reg.add_mesh(build_vertical_thin_glass("pane_flat", 0.55, 1.20, [1.0, 1.0, 1.0], 1.0, ior), false)
        .expect("flat pane");

    let cam = Camera { cell: room.at(0, 1), pos: [0.55, 0.50, 0.85], yaw: 0.0, pitch: 0.0, ..Camera::default() };
    let ev100 = 9.0;
    let p_exp = ev100_to_exposure(ev100);
    let post = manual_exposure(ev100);

    let measure_slab = |slab_id: Option<&str>| -> [f32; 3] {
        let mut r = renderer_for(&ctx, phys_cfg(RayQuality::High));
        r.set_probe_updates(false);
        r.upload_cells(&ctx.device, &ctx.queue, &packed);
        r.upload_material_overrides(&ctx.device, &ctx.queue, &reg);
        r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);

        let mut places = vec![MeshPlacement {
            mesh_id: "white_wall",
            pose: Pose::new(room.at(2, 1), 0.80, 0.50, 0.0),
            z_offset: 0.05,
            ..Default::default()
        }];
        if let Some(id) = slab_id {
            places.push(MeshPlacement {
                mesh_id: id,
                pose: Pose::new(room.at(1, 1), 0.50, 0.50, 0.0),
                z_offset: 0.25,
                ..Default::default()
            });
        }
        let frame = reg.build_gpu_frame(&world, &places);
        let _ = render_frames(&ctx, &mut r, 4, |reset| FrameScene {
            world: Some(&world),
            camera: cam,
            meshes: Some(&frame),
            sky: world.meta.sky,
            fog_density: 0.0,
            post,
            reset_history: reset,
            ..FrameScene::default()
        });
        let lin = read_resolved_linear(&ctx, &r);
        let lt = read_light_targets(&ctx, &r);
        let aux = lt.aux.as_ref().expect("aux");
        let (rw, rh) = r.render_size();
        let mut sum = [0.0f64; 3];
        let mut cnt = 0usize;
        for y in (rh / 2 - 5)..(rh / 2 + 5) {
            for x in (rw / 2 - 5)..(rw / 2 + 5) {
                let idx = (y * rw + x) as usize;
                if slab_id.is_some() {
                    let (_dv, cls, flags) = unpack_aux_bits(aux[idx][3]);
                    assert_eq!(cls, SURFACE_CLASS_SOLID_GLASS, "expected SURFACE_CLASS_SOLID_GLASS");
                    assert_ne!(flags & AUX_FLAG_REACTIVE, 0, "expected AUX_FLAG_REACTIVE on solid glass");
                }
                for ch in 0..3 {
                    sum[ch] += f64::from(lin[idx][ch]) / f64::from(p_exp);
                }
                cnt += 1;
            }
        }
        [
            (sum[0] / cnt as f64) as f32,
            (sum[1] / cnt as f64) as f32,
            (sum[2] / cnt as f64) as f32,
        ]
    };

    let bg = measure_slab(None);
    let thin = measure_slab(Some("slab_thin"));
    let thick = measure_slab(Some("slab_thick"));

    let f0 = fresnel_dielectric_cpu(1.0, 1.0 / ior);
    let f_two = (1.0 - f0) * (1.0 - f0);
    let sigma = [
        -att_col[0].ln() / att_dist,
        -att_col[1].ln() / att_dist,
        -att_col[2].ln() / att_dist,
    ];
    let d1_m = d1_cells * 2.0;
    let d2_m = d2_cells * 2.0;
    let exp_thin = [
        f_two * (-sigma[0] * d1_m).exp(),
        f_two * (-sigma[1] * d1_m).exp(),
        f_two * (-sigma[2] * d1_m).exp(),
    ];
    let exp_thick = [
        f_two * (-sigma[0] * d2_m).exp(),
        f_two * (-sigma[1] * d2_m).exp(),
        f_two * (-sigma[2] * d2_m).exp(),
    ];
    let exp_ratio = [
        (-sigma[0] * (d2_m - d1_m)).exp(),
        (-sigma[1] * (d2_m - d1_m)).exp(),
        (-sigma[2] * (d2_m - d1_m)).exp(),
    ];

    eprintln!(
        "R32b solid Beer-Lambert: thin/bg={:?} (exp={exp_thin:?}), thick/bg={:?} (exp={exp_thick:?}), \
         thick/thin={:?} (exp={exp_ratio:?})",
        [thin[0] / bg[0], thin[1] / bg[1], thin[2] / bg[2]],
        [thick[0] / bg[0], thick[1] / bg[1], thick[2] / bg[2]],
        [thick[0] / thin[0], thick[1] / thin[1], thick[2] / thin[2]],
    );

    for ch in 0..3 {
        let e1 = rel_error(thin[ch] / bg[ch], exp_thin[ch]);
        let e2 = rel_error(thick[ch] / bg[ch], exp_thick[ch]);
        let er = rel_error(thick[ch] / thin[ch], exp_ratio[ch]);
        assert!(e1 <= 0.05, "thin slab ch {ch}: rel={e1:.4}");
        assert!(e2 <= 0.05, "thick slab ch {ch}: rel={e2:.4}");
        assert!(er <= 0.05, "thick/thin ratio ch {ch}: rel={er:.4}");
    }
    assert!(thick[1] > thick[2] && thick[2] > thick[0], "green tint ordering lost: {thick:?}");

    // Snell refraction deflection check: tilt slab by 45 deg yaw in front of split red/blue wall.
    // Find the screen x column of the red/blue seam along the middle row; a refracted ray through
    // a tilted solid slab shifts the seam laterally relative to a flat thin glass pane.
    let find_seam_x = |glass_id: &str| -> f32 {
        let mut r = renderer_for(&ctx, phys_cfg(RayQuality::High));
        r.set_probe_updates(false);
        r.upload_cells(&ctx.device, &ctx.queue, &packed);
        r.upload_material_overrides(&ctx.device, &ctx.queue, &reg);
        r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);

        let yaw = 45.0f32.to_radians();
        let frame = reg.build_gpu_frame(
            &world,
            &[
                MeshPlacement {
                    mesh_id: "split_wall",
                    pose: Pose::new(room.at(2, 1), 0.80, 0.50, 0.0),
                    z_offset: 0.05,
                    ..Default::default()
                },
                MeshPlacement {
                    mesh_id: glass_id,
                    pose: Pose::new(room.at(1, 1), 0.50, 0.50, yaw),
                    z_offset: 0.25,
                    ..Default::default()
                },
            ],
        );
        let _ = render_frames(&ctx, &mut r, 2, |reset| FrameScene {
            world: Some(&world),
            camera: cam,
            meshes: Some(&frame),
            sky: world.meta.sky,
            fog_density: 0.0,
            post,
            reset_history: reset,
            ..FrameScene::default()
        });
        let lin = read_resolved_linear(&ctx, &r);
        let (rw, rh) = r.render_size();
        let y = rh / 2;
        let mut seam_x = None;
        for x in (rw / 2 - 24)..(rw / 2 + 24) {
            let p0 = lin[(y * rw + x) as usize];
            let p1 = lin[(y * rw + x + 1) as usize];
            let is_red0 = p0[0] > p0[2] * 1.5;
            let is_red1 = p1[0] > p1[2] * 1.5;
            if is_red0 != is_red1 {
                seam_x = Some(x as f32 + 0.5);
                break;
            }
        }
        seam_x.unwrap_or_else(|| panic!("{glass_id}: red/blue seam not found along centre row"))
    };

    let seam_thin = find_seam_x("pane_flat");
    let seam_solid = find_seam_x("slab_thick");
    let shift_px = (seam_solid - seam_thin).abs();
    eprintln!("R32b refraction seam shift: thin_x={seam_thin:.2}, solid_x={seam_solid:.2}, shift={shift_px:.2} px");
    assert!(shift_px >= 2.0, "tilted solid glass slab did not refract laterally: shift={shift_px:.2} px");
}

/// Test 3: Backlit translucent foliage leaf card glows brightly when `translucency > 0`
/// (matching `E_sun * base * translucency * abs(ndl) / PI`), stays dark when `translucency == 0`,
/// and respects back-side sun occlusion.
#[test]
fn translucent_foliage_backlit_by_sun_glows() {
    let Some(ctx) = physical_context_or_skip("translucent_foliage_backlit_by_sun_glows") else {
        return;
    };

    let mut wb = WorldBuilder::new();
    let room = wb.euclidean_room(3, 3, 0.0, 3.0, MAT_FLOOR, MAT_WALL, mat::SKY, false, 0);
    wb.open_boundary(&room);
    // Sun behind the leaf card (+x, +z at 45 deg), black sky dome so ONLY sun backlighting acts.
    let inv_s2 = std::f32::consts::FRAC_1_SQRT_2;
    let sun_dir = [inv_s2, 0.0, inv_s2];
    let sun_lux = 100_000.0f32;
    let sky = SkySettings {
        enabled: true,
        zenith_color: [0.0; 3],
        horizon_color: [0.0; 3],
        sun_intensity: 0.0,
        sun_dir,
        sun_color: [1.0, 1.0, 1.0],
        sun_illuminance_lux: sun_lux,
        ..SkySettings::default()
    };
    let world = wb.finish(LevelMeta {
        name: "r32b_foliage".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky,
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let packed = pack_cells(&world, &LightBake::flat(world.len(), 0.0));

    let leaf_base = [0.16f32, 0.56, 0.12];
    let translucency = 0.60f32;
    let mut reg = AssetRegistry::empty();
    reg.set_material_override(MAT_FLOOR, rgb_override([0.05, 0.05, 0.05], 1.0)).expect("floor");
    reg.set_material_override(MAT_WALL, rgb_override([0.05, 0.05, 0.05], 1.0)).expect("wall");
    reg.add_mesh(build_leaf_card("leaf_trans", 0.45, 1.00, leaf_base, translucency), false).expect("leaf trans");
    reg.add_mesh(build_leaf_card("leaf_opaque", 0.45, 1.00, leaf_base, 0.0), false).expect("leaf opaque");
    // Tall opaque blocker placed behind the leaf along +x to shadow the sun from behind.
    reg.add_mesh(build_leaf_card("sun_blocker", 0.90, 2.50, [0.05, 0.05, 0.05], 0.0), false).expect("blocker");

    let cam = Camera { cell: room.at(0, 1), pos: [0.65, 0.50, 0.80], yaw: 0.0, pitch: 0.0, ..Camera::default() };
    let ev100 = 13.0;
    let p_exp = ev100_to_exposure(ev100);
    let post = manual_exposure(ev100);

    let measure_leaf = |leaf_id: &str, with_blocker: bool, expect_foliage_cls: bool| -> [f32; 3] {
        let mut r = renderer_for(&ctx, phys_cfg(RayQuality::High));
        r.set_probe_updates(false);
        r.upload_cells(&ctx.device, &ctx.queue, &packed);
        r.upload_material_overrides(&ctx.device, &ctx.queue, &reg);
        r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);

        let mut places = vec![MeshPlacement {
            mesh_id: leaf_id,
            pose: Pose::new(room.at(1, 1), 0.35, 0.50, 0.0),
            z_offset: 0.30,
            ..Default::default()
        }];
        if with_blocker {
            places.push(MeshPlacement {
                mesh_id: "sun_blocker",
                pose: Pose::new(room.at(1, 1), 0.75, 0.50, 0.0),
                z_offset: 0.0,
                ..Default::default()
            });
        }
        let frame = reg.build_gpu_frame(&world, &places);
        let _ = render_frames(&ctx, &mut r, 4, |reset| FrameScene {
            world: Some(&world),
            camera: cam,
            meshes: Some(&frame),
            sky,
            fog_density: 0.0,
            post,
            reset_history: reset,
            ..FrameScene::default()
        });
        let lin = read_resolved_linear(&ctx, &r);
        let lt = read_light_targets(&ctx, &r);
        let aux = lt.aux.as_ref().expect("aux");
        let g = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");
        let (rw, rh) = r.render_size();
        let mut sum = [0.0f64; 3];
        let mut cnt = 0usize;
        for y in (rh / 2 - 6)..(rh / 2 + 6) {
            for x in (rw / 2 - 6)..(rw / 2 + 6) {
                let idx = (y * rw + x) as usize;
                assert_eq!(g.samples[idx].surf, GBufferSample::SURF_MESH);
                if expect_foliage_cls {
                    let (_dv, cls, _flags) = unpack_aux_bits(aux[idx][3]);
                    assert_eq!(cls, SURFACE_CLASS_FOLIAGE, "expected SURFACE_CLASS_FOLIAGE");
                }
                for ch in 0..3 {
                    sum[ch] += f64::from(lin[idx][ch]) / f64::from(p_exp);
                }
                cnt += 1;
            }
        }
        [
            (sum[0] / cnt as f64) as f32,
            (sum[1] / cnt as f64) as f32,
            (sum[2] / cnt as f64) as f32,
        ]
    };

    let lit_trans = measure_leaf("leaf_trans", false, true);
    let lit_opaque = measure_leaf("leaf_opaque", false, false);
    let blocked_trans = measure_leaf("leaf_trans", true, true);

    let factor = sun_lux * translucency * inv_s2 / PI;
    let expected = [leaf_base[0] * factor, leaf_base[1] * factor, leaf_base[2] * factor];
    eprintln!("R32b foliage: trans={lit_trans:?} (exp={expected:?}), opaque={lit_opaque:?}, blocked={blocked_trans:?}");

    assert!(luma(lit_opaque) < 1.0, "opaque backlit leaf should stay dark: {lit_opaque:?}");
    assert!(
        luma(blocked_trans) < 0.02 * luma(lit_trans),
        "back-side sun shadow blocker failed: blocked={blocked_trans:?} vs lit={lit_trans:?}"
    );
    for ch in 0..3 {
        let err = rel_error(lit_trans[ch], expected[ch]);
        assert!(
            err <= 0.05,
            "backlit foliage ch {ch} mismatch: got={:.2}, exp={:.2}, rel={err:.4}",
            lit_trans[ch],
            expected[ch]
        );
    }
}
