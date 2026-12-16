//! R14: mesh PBR primary shading — authored normal, ORM, and emissive maps in physical mode
//! (always) and stylised mode (when `authored = true`), tangent frame invariance under mirrors,
//! upscaling LOD bias, Toksvig normal-mip variance widening, and 2048-class base textures.

use manifold_assets::gltf_mesh::MESH_TEX_BYTES;
use manifold_assets::mesh_material::{GrainMode, MeshMaterial, MeshNormalConvention};
use manifold_assets::mesh_texture::{
    HUGE_MESH_TEX_BYTES, HUGE_MESH_TEX_SIZE, LARGE_MESH_TEX_BYTES, LARGE_MESH_TEX_SIZE, MeshTexClass,
};
use manifold_assets::starter::MeshPlacement;
use manifold_assets::{AssetRegistry, CoordSpace, MESH_TEX_SIZE, MeshAsset, MeshNode, NO_MESH_TEX, PartBuilder};
use manifold_core::WorldBuilder;
use manifold_core::consts::{CEIL, mat};
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{EdgeKind, GeometryMode, LevelMeta, Pose, SkySettings, World};
use manifold_render::test_support::{
    gpu_context_or_skip, manual_exposure, mean_luminance, physical_context_or_skip, read_light_targets,
    read_resolved_linear, rel_error, render_frames, renderer_for,
};
use manifold_render::{
    DEFAULT_PHYSICAL_EV100, DebugView, DynamicLightInput, FrameScene, GpuContext, QualityPreset, RayQuality,
    RenderConfig, STYL_TO_NITS, ShadingModel, UpscaleMode, ev100_to_exposure,
};

const W: u32 = 320;
const H: u32 = 180;
const FOV_Y_DEG: f32 = 50.0;
const QUAD_SIZE: f32 = 0.5;
const QUAD_Z: f32 = 0.45;
const QUAD_X: f32 = 0.72;
const CAM_X: f32 = 0.14;
/// Manual EV100 for non-emissive physical tests: keeps pre-exposed linear values comfortably in
/// f16 range both before and after R5 physical light scaling.
const TEST_EV100: f32 = 4.0;

fn single_root() -> Vec<MeshNode> {
    vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])]
}

fn solid_layer(side: u32, rgba: [u8; 4]) -> Vec<u8> {
    let n = (side * side) as usize;
    let mut out = Vec::with_capacity(n * 4);
    for _ in 0..n {
        out.extend_from_slice(&rgba);
    }
    out
}

/// Encode a unit tangent-space normal `(nx, ny, nz)` into RGBA8 with `alpha = 255`.
fn encode_normal_rgba(nx: f32, ny: f32, nz: f32) -> [u8; 4] {
    let len = (nx * nx + ny * ny + nz * nz).sqrt().max(1.0e-6);
    let to_u8 = |v: f32| ((v / len * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
    [to_u8(nx), to_u8(ny), to_u8(nz), 255]
}

/// Checkerboard texture (`tile` texels per square) of two opaque sRGB colours.
fn checker_layer(side: u32, tile: u32, a: [u8; 4], b: [u8; 4]) -> Vec<u8> {
    let mut out = Vec::with_capacity((side * side * 4) as usize);
    for y in 0..side {
        for x in 0..side {
            let c = if ((x / tile) + (y / tile)).is_multiple_of(2) { a } else { b };
            out.extend_from_slice(&c);
        }
    }
    out
}

/// Build an upright quad facing `-X` (toward a camera looking `+X`), UVs upright (`v=0` at top
/// `+Z`, `v=1` at bottom; `u=0` at `+Y`, `u=1` at `-Y`).
#[allow(clippy::too_many_arguments)]
fn build_quad_mesh(
    id: &str,
    size: f32,
    base_color: [f32; 4],
    tri_tex_layer: u32,
    rough: f32,
    metallic: f32,
    uvs: [[f32; 2]; 4],
    textures_256: Vec<Vec<u8>>,
    textures_1024: Vec<Vec<u8>>,
    textures_2048: Vec<Vec<u8>>,
    material: Option<MeshMaterial>,
) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.set_texture(tri_tex_layer);
    pb.set_metallic(metallic);
    pb.add_quad_uv(
        [[0.0, 0.5, 0.0], [0.0, -0.5, 0.0], [0.0, -0.5, 1.0], [0.0, 0.5, 1.0]],
        uvs,
        [-1.0, 0.0, 0.0],
        base_color,
        rough,
        0.0,
    );
    let mut part = pb.finish();
    if material.is_some() {
        part.surface.material = 1;
    }
    let mut asset = MeshAsset::finish_full(
        id,
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        single_root(),
        vec![part],
        Vec::new(),
        textures_256,
        size,
    );
    if !textures_1024.is_empty() {
        asset = asset.with_large_textures(textures_1024);
    }
    if !textures_2048.is_empty() {
        asset = asset.with_huge_textures(textures_2048);
    }
    if let Some(m) = material {
        asset = asset.with_materials(vec![m]);
    }
    asset
}

const UPRIGHT_UVS: [[f32; 2]; 4] = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];

fn closed_room_world() -> (World, u32) {
    let mut b = WorldBuilder::new();
    let room = b.euclidean_room(1, 1, 0.0, CEIL, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, false, 0);
    let cell = room.at(0, 0);
    let world = b.finish(LevelMeta {
        sky: SkySettings { enabled: false, ..SkySettings::default() },
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    (world, cell)
}

fn open_sky_world(sky: SkySettings) -> (World, u32) {
    let mut b = WorldBuilder::new();
    let room = b.euclidean_room(3, 3, 0.0, 1.6, mat::CONCRETE, mat::PLASTER, mat::SKY, false, 0);
    let cell = room.at(1, 1);
    let world = b.finish(LevelMeta { sky, fog_density: 0.0, ..LevelMeta::default() });
    (world, cell)
}

fn center_camera(cell: u32, cam_x: f32, z: f32) -> Camera {
    Camera { cell, pos: [cam_x, 0.5, z], yaw: 0.0, pitch: 0.0, fov_y: FOV_Y_DEG.to_radians(), ..Camera::default() }
}

fn point_light(cell: u32, pos: [f32; 3], intensity: f32) -> DynamicLightInput {
    // Several tangent-frame tests place grazing probe lights outside the 1x1 closed room walls
    // (`y < 0` or `y > 1`) and test shading normals rather than wall shadow occlusion.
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

fn center_patch_linear(px: &[[f32; 4]], w: u32, h: u32, half: u32) -> Vec<[f32; 4]> {
    let cx = w / 2;
    let cy = h / 2;
    let mut out = Vec::with_capacity(((half * 2) * (half * 2)) as usize);
    for y in (cy - half)..(cy + half) {
        for x in (cx - half)..(cx + half) {
            out.push(px[(y * w + x) as usize]);
        }
    }
    out
}

/// Sample an RGBA8 patch inside one triangle of the quad (lower-right quadrant, avoiding both the
/// built-in HUD crosshair at the screen centre and the quad's shared diagonal edge).
fn quad_patch_rgba8(rgba: &[u8], w: u32, h: u32, half: u32) -> Vec<[u8; 4]> {
    let cx = w / 2 + 32;
    let cy = h / 2 + 28;
    let mut out = Vec::with_capacity(((half * 2) * (half * 2)) as usize);
    for y in (cy - half)..(cy + half) {
        for x in (cx - half)..(cx + half) {
            let o = ((y * w + x) * 4) as usize;
            out.push([rgba[o], rgba[o + 1], rgba[o + 2], rgba[o + 3]]);
        }
    }
    out
}

fn max_luminance(px: &[[f32; 4]]) -> f32 {
    px.iter().map(|&[r, g, b, _]| 0.2126 * r + 0.7152 * g + 0.0722 * b).filter(|v| v.is_finite()).fold(0.0f32, f32::max)
}

fn std_dev_luminance_linear(px: &[[f32; 4]]) -> f32 {
    if px.is_empty() {
        return 0.0;
    }
    let vals: Vec<f32> = px.iter().map(|&[r, g, b, _]| 0.2126 * r + 0.7152 * g + 0.0722 * b).collect();
    let mean = vals.iter().sum::<f32>() / vals.len() as f32;
    let var = vals.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / vals.len() as f32;
    var.sqrt()
}

#[allow(clippy::too_many_arguments)]
fn render_physical_quad(
    ctx: &GpuContext,
    world: &World,
    bake_ambient: f32,
    reg: &AssetRegistry,
    placements: &[MeshPlacement<'_>],
    camera: Camera,
    lights: &[DynamicLightInput],
    ev100: f32,
    quality: RayQuality,
) -> (Vec<[f32; 4]>, u32, u32) {
    let frame = reg.build_gpu_frame(world, placements);
    let cfg = RenderConfig {
        shading: ShadingModel::Physical,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (W, H),
        quality,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(ctx, cfg);
    if bake_ambient == 0.0 {
        r.set_probe_updates(false);
    }
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(world, &LightBake::flat(world.len(), bake_ambient)));
    r.upload_mesh_assets(&ctx.device, &ctx.queue, reg);
    let post = manual_exposure(ev100);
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

/// Test 1: normal map tilting 30° toward +u, flat, and toward -u under a light on the +u side.
#[test]
fn normal_map_tilting_toward_the_light_brightens() {
    let Some(ctx) = physical_context_or_skip("normal_map_tilting_toward_the_light_brightens") else { return };
    let (world, cell) = closed_room_world();
    let ang = 30.0f32.to_radians();
    let (s, c) = ang.sin_cos();

    let render_case = |id: &str, normal_rgba: Option<[u8; 4]>| -> f32 {
        let mut reg = AssetRegistry::empty();
        let (texs, norm_layer) = match normal_rgba {
            Some(rgba) => (vec![solid_layer(MESH_TEX_SIZE, rgba)], 0u32),
            None => (Vec::new(), NO_MESH_TEX),
        };
        let mat = MeshMaterial {
            name: id.into(),
            normal_layer: norm_layer,
            roughness: 0.85,
            metallic: 0.0,
            ..MeshMaterial::default()
        };
        let mesh = build_quad_mesh(
            id,
            QUAD_SIZE,
            [0.75, 0.75, 0.75, 1.0],
            NO_MESH_TEX,
            0.85,
            0.0,
            UPRIGHT_UVS,
            texs,
            Vec::new(),
            Vec::new(),
            Some(mat),
        );
        reg.add_mesh(mesh, false).unwrap();
        let placement = MeshPlacement {
            mesh_id: id,
            pose: Pose::new(cell, QUAD_X, 0.5, 0.0),
            z_offset: QUAD_Z,
            scale: 1.0,
            ..Default::default()
        };
        // +u is toward -Y for our upright quad facing -X; put the light on the +u side.
        let light = point_light(cell, [QUAD_X - 0.30, 0.5 - 0.55, QUAD_Z + QUAD_SIZE * 0.5], 3.0);
        let cam = center_camera(cell, CAM_X, QUAD_Z + QUAD_SIZE * 0.5);
        let (lin, rw, rh) = render_physical_quad(
            &ctx,
            &world,
            0.0,
            &reg,
            &[placement],
            cam,
            &[light],
            DEFAULT_PHYSICAL_EV100,
            RayQuality::Low,
        );
        mean_luminance(&center_patch_linear(&lin, rw, rh, 24))
    };

    let lum_plus_u = render_case("n_plus_u", Some(encode_normal_rgba(s, 0.0, c)));
    let lum_none = render_case("n_none", None);
    let lum_minus_u = render_case("n_minus_u", Some(encode_normal_rgba(-s, 0.0, c)));

    assert!(lum_plus_u > lum_none * 1.10, "expected +u tilt ({lum_plus_u:.4}) > none ({lum_none:.4}) by >= 10%");
    assert!(lum_none > lum_minus_u * 1.10, "expected none ({lum_none:.4}) > -u tilt ({lum_minus_u:.4}) by >= 10%");
}

/// Test 2: OpenGL green (+Y = image up) brightens under an overhead light; DirectX flips it.
#[test]
fn green_points_up_and_directx_flips_it() {
    let Some(ctx) = physical_context_or_skip("green_points_up_and_directx_flips_it") else { return };
    let (world, cell) = closed_room_world();
    let ang = 30.0f32.to_radians();
    let (s, c) = ang.sin_cos();

    let render_case = |id: &str, normal_rgba: Option<[u8; 4]>, conv: MeshNormalConvention| -> f32 {
        let mut reg = AssetRegistry::empty();
        let (texs, norm_layer) = match normal_rgba {
            Some(rgba) => (vec![solid_layer(MESH_TEX_SIZE, rgba)], 0u32),
            None => (Vec::new(), NO_MESH_TEX),
        };
        let mat = MeshMaterial {
            name: id.into(),
            normal_layer: norm_layer,
            roughness: 0.85,
            metallic: 0.0,
            normal_convention: conv,
            ..MeshMaterial::default()
        };
        let mesh = build_quad_mesh(
            id,
            QUAD_SIZE,
            [0.75, 0.75, 0.75, 1.0],
            NO_MESH_TEX,
            0.85,
            0.0,
            UPRIGHT_UVS,
            texs,
            Vec::new(),
            Vec::new(),
            Some(mat),
        );
        reg.add_mesh(mesh, false).unwrap();
        let placement = MeshPlacement {
            mesh_id: id,
            pose: Pose::new(cell, QUAD_X, 0.5, 0.0),
            z_offset: QUAD_Z,
            scale: 1.0,
            ..Default::default()
        };
        // Light above the quad (+Z).
        let light = point_light(cell, [QUAD_X - 0.30, 0.5, QUAD_Z + QUAD_SIZE * 0.5 + 0.55], 3.0);
        let cam = center_camera(cell, CAM_X, QUAD_Z + QUAD_SIZE * 0.5);
        let (lin, rw, rh) = render_physical_quad(
            &ctx,
            &world,
            0.0,
            &reg,
            &[placement],
            cam,
            &[light],
            DEFAULT_PHYSICAL_EV100,
            RayQuality::Low,
        );
        mean_luminance(&center_patch_linear(&lin, rw, rh, 24))
    };

    let up_rgba = encode_normal_rgba(0.0, s, c);
    let lum_gl = render_case("n_gl_up", Some(up_rgba), MeshNormalConvention::OpenGl);
    let lum_flat = render_case("n_flat", None, MeshNormalConvention::OpenGl);
    let lum_dx = render_case("n_dx_up", Some(up_rgba), MeshNormalConvention::DirectX);

    assert!(lum_gl > lum_flat * 1.10, "expected OpenGL +Y normal ({lum_gl:.4}) > flat ({lum_flat:.4}) by >= 10%");
    assert!(lum_dx < lum_flat * 0.90, "expected DirectX flipped normal ({lum_dx:.4}) < flat ({lum_flat:.4}) by >= 10%");
}

/// Test 3: tangent frame stays right directly, on a mirrored instance, and through a mirrored portal.
#[test]
fn mirrors_keep_the_frame() {
    let Some(ctx) = physical_context_or_skip("mirrors_keep_the_frame") else { return };
    let ang = 30.0f32.to_radians();
    let (s, c) = ang.sin_cos();
    let tilt_rgba = encode_normal_rgba(s, 0.0, c);
    let flat_rgba = encode_normal_rgba(0.0, 0.0, 1.0);

    let make_reg = |normal_rgba: [u8; 4]| -> AssetRegistry {
        let mut reg = AssetRegistry::empty();
        let mat = MeshMaterial {
            name: "q".into(),
            normal_layer: 0,
            roughness: 0.85,
            metallic: 0.0,
            ..MeshMaterial::default()
        };
        let mesh = build_quad_mesh(
            "q",
            QUAD_SIZE,
            [0.75, 0.75, 0.75, 1.0],
            NO_MESH_TEX,
            0.85,
            0.0,
            UPRIGHT_UVS,
            vec![solid_layer(MESH_TEX_SIZE, normal_rgba)],
            Vec::new(),
            Vec::new(),
            Some(mat),
        );
        reg.add_mesh(mesh, false).unwrap();
        reg
    };
    let reg_tilt = make_reg(tilt_rgba);
    let reg_flat = make_reg(flat_rgba);

    // (a) Direct & (b) Mirrored instance in a single closed room.
    let (world_room, cell) = closed_room_world();
    let mid_z = QUAD_Z + QUAD_SIZE * 0.5;
    let cam_room = center_camera(cell, CAM_X, mid_z);
    for (label, mirror, light_y) in [("direct", false, 0.5 - 0.55), ("mirrored_instance", true, 0.5 + 0.55)] {
        let mut pose = Pose::new(cell, QUAD_X, 0.5, 0.0);
        pose.mirror = mirror;
        let p = MeshPlacement { mesh_id: "q", pose, z_offset: QUAD_Z, scale: 1.0, ..Default::default() };
        let light = point_light(cell, [QUAD_X - 0.30, light_y, mid_z], 3.0);
        let (lt, rw, rh) = render_physical_quad(
            &ctx,
            &world_room,
            0.0,
            &reg_tilt,
            std::slice::from_ref(&p),
            cam_room,
            &[light],
            DEFAULT_PHYSICAL_EV100,
            RayQuality::Low,
        );
        let (lf, _, _) = render_physical_quad(
            &ctx,
            &world_room,
            0.0,
            &reg_flat,
            &[p],
            cam_room,
            &[light],
            DEFAULT_PHYSICAL_EV100,
            RayQuality::Low,
        );
        let mt = mean_luminance(&center_patch_linear(&lt, rw, rh, 20));
        let mf = mean_luminance(&center_patch_linear(&lf, rw, rh, 20));
        assert!(mt > mf * 1.10, "{label}: expected +u tilt ({mt:.4}) > flat ({mf:.4}) by >= 10%");
    }

    // (c) Through a mirrored doorway (as `portals` builds one: +X edge of cell A to -X edge of cell B with flip=true).
    let mut b = WorldBuilder::new();
    let a = b.euclidean_room(1, 1, 0.0, CEIL, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, false, 0);
    let rc = b.euclidean_room(1, 1, 0.0, CEIL, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, false, 0);
    b.link_ex(a.at(0, 0), 0, rc.at(0, 0), 2, EdgeKind::Open, true, 0.0);
    let world_portal = b.finish(LevelMeta {
        geometry_mode: GeometryMode::NonEuclidean,
        sky: SkySettings { enabled: false, ..SkySettings::default() },
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let cam_portal = center_camera(a.at(0, 0), 0.40, mid_z);
    let p_rc = MeshPlacement {
        mesh_id: "q",
        pose: Pose::new(rc.at(0, 0), 0.35, 0.5, 0.0),
        z_offset: QUAD_Z,
        scale: 1.0,
        ..Default::default()
    };
    // Both quad and +u-side light live in cell `rc`, seen through the mirrored portal from `a`.
    let light_rc = point_light(rc.at(0, 0), [0.35 - 0.25, 0.5 - 0.55, mid_z], 3.0);
    let (lt, rw, rh) = render_physical_quad(
        &ctx,
        &world_portal,
        0.0,
        &reg_tilt,
        std::slice::from_ref(&p_rc),
        cam_portal,
        &[light_rc],
        DEFAULT_PHYSICAL_EV100,
        RayQuality::Low,
    );
    let (lf, _, _) = render_physical_quad(
        &ctx,
        &world_portal,
        0.0,
        &reg_flat,
        &[p_rc],
        cam_portal,
        &[light_rc],
        DEFAULT_PHYSICAL_EV100,
        RayQuality::Low,
    );
    let mt = mean_luminance(&center_patch_linear(&lt, rw, rh, 16));
    let mf = mean_luminance(&center_patch_linear(&lf, rw, rh, 16));
    assert!(mt > mf * 1.10, "mirrored_portal: expected +u tilt ({mt:.4}) > flat ({mf:.4}) by >= 10%");
}

/// Test 4: ORM scales roughness (g), metallic (b), and does not darken direct sun (r).
#[test]
fn orm_scales_roughness_metallic_and_only_indirect_occlusion() {
    let Some(ctx) = physical_context_or_skip("orm_scales_roughness_metallic_and_only_indirect_occlusion") else {
        return;
    };
    let (world, cell) = closed_room_world();
    let mid_z = QUAD_Z + QUAD_SIZE * 0.5;
    let cam = center_camera(cell, CAM_X, mid_z);

    let render_orm = |id: &str,
                      rough_f: f32,
                      metal_f: f32,
                      orm_rgba: [u8; 4],
                      w: &World,
                      c: u32,
                      cam: Camera,
                      lights: &[DynamicLightInput]|
     -> Vec<[f32; 4]> {
        let mut reg = AssetRegistry::empty();
        let mat = MeshMaterial {
            name: id.into(),
            orm_layer: 0,
            roughness: rough_f,
            metallic: metal_f,
            occlusion_strength: 1.0,
            ..MeshMaterial::default()
        };
        let mesh = build_quad_mesh(
            id,
            QUAD_SIZE,
            [0.85, 0.85, 0.85, 1.0],
            NO_MESH_TEX,
            rough_f,
            metal_f,
            UPRIGHT_UVS,
            vec![solid_layer(MESH_TEX_SIZE, orm_rgba)],
            Vec::new(),
            Vec::new(),
            Some(mat),
        );
        reg.add_mesh(mesh, false).unwrap();
        let p = MeshPlacement {
            mesh_id: id,
            pose: Pose::new(c, QUAD_X, 0.5, 0.0),
            z_offset: QUAD_Z,
            scale: 1.0,
            ..Default::default()
        };
        let (lin, rw, rh) = render_physical_quad(&ctx, w, 0.0, &reg, &[p], cam, lights, TEST_EV100, RayQuality::Low);
        center_patch_linear(&lin, rw, rh, 24)
    };

    // 4a. Roughness g = 0.2 vs 1.0 under a small coaxial light: specular peak at least 2x.
    let spec_light = point_light(cell, [CAM_X + 0.05, 0.5, mid_z], 2.0);
    let smooth_patch = render_orm("orm_g02", 1.0, 0.0, [255, 51, 0, 255], &world, cell, cam, &[spec_light]);
    let rough_patch = render_orm("orm_g10", 1.0, 0.0, [255, 255, 0, 255], &world, cell, cam, &[spec_light]);
    let peak_smooth = max_luminance(&smooth_patch);
    let peak_rough = max_luminance(&rough_patch);
    assert!(
        peak_smooth >= peak_rough * 2.0,
        "expected smooth ORM g=0.2 peak ({peak_smooth:.4}) >= 2x rough g=1.0 peak ({peak_rough:.4})"
    );

    // 4b. Metallic b = 1 with metallic factor 1 vs metallic factor 0, viewed off-highlight:
    // diffuse is suppressed on the metal.
    let off_cam = Camera {
        cell,
        pos: [QUAD_X - 0.30, 0.5 + 0.35, mid_z],
        yaw: (-0.35f32).atan2(0.30),
        pitch: 0.0,
        fov_y: FOV_Y_DEG.to_radians(),
        ..Camera::default()
    };
    let same_side_light = point_light(cell, [QUAD_X - 0.30, 0.5 + 0.35, mid_z + 0.35], 3.0);
    // Use moderate roughness (0.25) so the specular lobe stays tight and off-highlight radiance
    // reflects diffuse suppression rather than broad rough-GGX scattering.
    let metal_patch = render_orm("orm_b1", 0.25, 1.0, [255, 255, 255, 255], &world, cell, off_cam, &[same_side_light]);
    let dielectric_patch =
        render_orm("orm_b0", 0.25, 0.0, [255, 255, 255, 255], &world, cell, off_cam, &[same_side_light]);
    let lum_metal = mean_luminance(&metal_patch);
    let lum_diel = mean_luminance(&dielectric_patch);
    assert!(
        lum_metal < lum_diel * 0.35,
        "expected metallic=1 ({lum_metal:.4}) far darker than metallic=0 ({lum_diel:.4}) away from specular"
    );

    // 4c. Occlusion r = 0 vs r = 1 with direct sun only (sky SH zero): equal within 2%.
    let sun_only_sky = SkySettings {
        enabled: true,
        zenith_color: [0.0; 3],
        horizon_color: [0.0; 3],
        sun_dir: [-0.45, 0.0, 0.893],
        sun_color: [1.0, 1.0, 1.0],
        sun_intensity: 0.0,
        ..SkySettings::default()
    };
    let (sun_world, sun_cell) = open_sky_world(sun_only_sky);
    let sun_cam = center_camera(sun_cell, CAM_X, mid_z);
    let occ0 = render_orm("orm_r0", 0.85, 0.0, [0, 255, 0, 255], &sun_world, sun_cell, sun_cam, &[]);
    let occ1 = render_orm("orm_r1", 0.85, 0.0, [255, 255, 0, 255], &sun_world, sun_cell, sun_cam, &[]);
    let l0 = mean_luminance(&occ0);
    let l1 = mean_luminance(&occ1);
    assert!(l1 > 0.01, "expected direct sun illumination, got {l1}");
    assert!(
        rel_error(l0, l1) <= 0.02,
        "direct sun must ignore ORM occlusion: r=0 ({l0:.5}) vs r=1 ({l1:.5}), rel={:.4}",
        rel_error(l0, l1)
    );
}

/// Companion to Test 4: asserts exact zero-diffuse on metals and indirect sky occlusion after R5.
#[test]
fn orm_zero_diffuse_and_indirect_occlusion_after_r5() {
    let Some(ctx) = physical_context_or_skip("orm_zero_diffuse_and_indirect_occlusion_after_r5") else { return };
    let sky_only = SkySettings {
        enabled: true,
        zenith_color: [0.4, 0.6, 0.95],
        horizon_color: [0.6, 0.7, 0.85],
        sun_dir: [0.0, 0.0, -1.0],
        sun_color: [0.0; 3],
        sun_intensity: 0.0,
        ..SkySettings::default()
    };
    let (world, cell) = open_sky_world(sky_only);
    let mid_z = QUAD_Z + QUAD_SIZE * 0.5;
    let cam = center_camera(cell, CAM_X, mid_z);

    let render_occ = |id: &str, r_byte: u8| -> f32 {
        let mut reg = AssetRegistry::empty();
        let mat = MeshMaterial {
            name: id.into(),
            orm_layer: 0,
            roughness: 0.9,
            metallic: 0.0,
            occlusion_strength: 1.0,
            ..MeshMaterial::default()
        };
        let mesh = build_quad_mesh(
            id,
            QUAD_SIZE,
            [0.85, 0.85, 0.85, 1.0],
            NO_MESH_TEX,
            0.9,
            0.0,
            UPRIGHT_UVS,
            vec![solid_layer(MESH_TEX_SIZE, [r_byte, 255, 0, 255])],
            Vec::new(),
            Vec::new(),
            Some(mat),
        );
        reg.add_mesh(mesh, false).unwrap();
        let p = MeshPlacement {
            mesh_id: id,
            pose: Pose::new(cell, QUAD_X, 0.5, 0.0),
            z_offset: QUAD_Z,
            scale: 1.0,
            ..Default::default()
        };
        let (lin, rw, rh) =
            render_physical_quad(&ctx, &world, 1.0, &reg, &[p], cam, &[], DEFAULT_PHYSICAL_EV100, RayQuality::Low);
        mean_luminance(&center_patch_linear(&lin, rw, rh, 24))
    };

    let l_occ0 = render_occ("sky_r0", 0);
    let l_occ1 = render_occ("sky_r1", 255);
    assert!(
        l_occ0 < l_occ1 * 0.25,
        "expected ORM r=0 ({l_occ0:.5}) much darker than r=1 ({l_occ1:.5}) under indirect sky light"
    );
}

/// Test 5: physical emission is in cd/m2 (`emissive * STYL_TO_NITS * P`).
#[test]
fn emission_is_in_nits() {
    let Some(ctx) = physical_context_or_skip("emission_is_in_nits") else { return };
    let (world, cell) = closed_room_world();
    let mid_z = QUAD_Z + QUAD_SIZE * 0.5;
    let cam = center_camera(cell, CAM_X, mid_z);

    let mut reg = AssetRegistry::empty();
    let emit = [2.0f32, 1.0, 0.5];
    let mat = MeshMaterial {
        name: "em".into(),
        emissive_layer: 0,
        emissive: emit,
        roughness: 0.9,
        metallic: 0.0,
        ..MeshMaterial::default()
    };
    let mesh = build_quad_mesh(
        "em",
        QUAD_SIZE,
        [0.0, 0.0, 0.0, 1.0],
        NO_MESH_TEX,
        0.9,
        0.0,
        UPRIGHT_UVS,
        vec![solid_layer(MESH_TEX_SIZE, [255, 255, 255, 255])],
        Vec::new(),
        Vec::new(),
        Some(mat),
    );
    reg.add_mesh(mesh, false).unwrap();
    let p = MeshPlacement {
        mesh_id: "em",
        pose: Pose::new(cell, QUAD_X, 0.5, 0.0),
        z_offset: QUAD_Z,
        scale: 1.0,
        ..Default::default()
    };
    let (lin, rw, rh) =
        render_physical_quad(&ctx, &world, 0.0, &reg, &[p], cam, &[], DEFAULT_PHYSICAL_EV100, RayQuality::Off);
    let patch = center_patch_linear(&lin, rw, rh, 24);
    let n = patch.len() as f32;
    let mean = [
        patch.iter().map(|p| p[0]).sum::<f32>() / n,
        patch.iter().map(|p| p[1]).sum::<f32>() / n,
        patch.iter().map(|p| p[2]).sum::<f32>() / n,
    ];
    let p_exp = ev100_to_exposure(DEFAULT_PHYSICAL_EV100);
    for c in 0..3 {
        let expect = emit[c] * STYL_TO_NITS * p_exp;
        assert!(
            rel_error(mean[c], expect) <= 0.03,
            "channel {c}: got {:.5}, expected {:.5} (rel={:.4})",
            mean[c],
            expect,
            rel_error(mean[c], expect)
        );
    }
}

/// Test 6: `authored` turns maps on in stylised mode only where set, and `grain` toggles micro-grain.
#[test]
fn authored_turns_maps_on_in_stylised_only_where_set() {
    let Some(ctx) = gpu_context_or_skip("authored_turns_maps_on_in_stylised_only_where_set") else { return };
    let (world, cell) = closed_room_world();
    let mid_z = QUAD_Z + QUAD_SIZE * 0.5;
    let cam = center_camera(cell, CAM_X, mid_z);
    let light = point_light(cell, [QUAD_X - 0.30, 0.5 - 0.55, mid_z], 3.0);
    let lights = [light];
    let ang = 30.0f32.to_radians();
    let tilt_rgba = encode_normal_rgba(ang.sin(), 0.0, ang.cos());

    let render_styl = |id: &str,
                       mat: Option<MeshMaterial>,
                       texs: Vec<Vec<u8>>,
                       base_word: u32,
                       view: DebugView|
     -> (Vec<u8>, Vec<[f32; 4]>, u32, u32) {
        let mut reg = AssetRegistry::empty();
        let mesh = build_quad_mesh(
            id,
            QUAD_SIZE,
            [0.72, 0.72, 0.72, 1.0],
            base_word,
            0.75,
            0.0,
            UPRIGHT_UVS,
            texs,
            Vec::new(),
            Vec::new(),
            mat,
        );
        reg.add_mesh(mesh, false).unwrap();
        let frame = reg.build_gpu_frame(
            &world,
            &[MeshPlacement {
                mesh_id: id,
                pose: Pose::new(cell, QUAD_X, 0.5, 0.0),
                z_offset: QUAD_Z,
                scale: 1.0,
                ..Default::default()
            }],
        );
        let cfg = RenderConfig {
            shading: ShadingModel::Stylised,
            debug_view: view,
            upscale_mode: UpscaleMode::Bilinear,
            output_size: (W, H),
            quality: RayQuality::Low,
            ..RenderConfig::default()
        };
        let mut r = renderer_for(&ctx, cfg);
        r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(&world, &LightBake::flat(world.len(), 0.0)));
        r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);
        let rgba = render_frames(&ctx, &mut r, 1, |reset| FrameScene {
            world: Some(&world),
            camera: cam,
            meshes: Some(&frame),
            dynamic_lights: &lights,
            sky: world.meta.sky,
            fog_density: 0.0,
            reset_history: reset,
            ..FrameScene::default()
        });
        let lin = read_resolved_linear(&ctx, &r);
        let (rw, rh) = r.render_size();
        (rgba, lin, rw, rh)
    };

    let (rgba_id0, lin_id0, rw, rh) = render_styl("s_id0", None, Vec::new(), NO_MESH_TEX, DebugView::None);
    let mat_unauthored = MeshMaterial {
        name: "u".into(),
        normal_layer: 0,
        roughness: 0.75,
        metallic: 0.0,
        authored: false,
        ..MeshMaterial::default()
    };
    let (rgba_unauth, _, _, _) = render_styl(
        "s_unauth",
        Some(mat_unauthored),
        vec![solid_layer(MESH_TEX_SIZE, tilt_rgba)],
        NO_MESH_TEX,
        DebugView::None,
    );
    assert_eq!(
        quad_patch_rgba8(&rgba_unauth, W, H, 16),
        quad_patch_rgba8(&rgba_id0, W, H, 16),
        "non-authored material in stylised mode must match id 0 byte-for-byte"
    );

    let mat_auth_off = MeshMaterial {
        name: "a_off".into(),
        normal_layer: 0,
        roughness: 0.75,
        metallic: 0.0,
        authored: true,
        grain: GrainMode::Off,
        ..MeshMaterial::default()
    };
    let (_, lin_auth_off, _, _) = render_styl(
        "s_auth_off",
        Some(mat_auth_off.clone()),
        vec![solid_layer(MESH_TEX_SIZE, tilt_rgba)],
        NO_MESH_TEX,
        DebugView::None,
    );
    let m0 = mean_luminance(&center_patch_linear(&lin_id0, rw, rh, 24));
    let ma = mean_luminance(&center_patch_linear(&lin_auth_off, rw, rh, 24));
    assert!(
        rel_error(ma, m0) >= 0.05,
        "authored normal map in stylised mode must change shading by >= 5% (id0={m0:.4}, auth={ma:.4})"
    );

    // Grain toggle on authored textured quad (checked in Albedo view).
    let tex_base = solid_layer(MESH_TEX_SIZE, [160, 160, 160, 255]);
    let mat_grain_off = MeshMaterial {
        name: "g_off".into(),
        base_layer: 0,
        normal_layer: 1,
        roughness: 0.75,
        metallic: 0.0,
        authored: true,
        grain: GrainMode::Off,
        ..MeshMaterial::default()
    };
    let mat_grain_on = MeshMaterial { grain: GrainMode::On, ..mat_grain_off.clone() };
    let (alb_off, _, _, _) = render_styl(
        "s_goff",
        Some(mat_grain_off),
        vec![tex_base.clone(), solid_layer(MESH_TEX_SIZE, tilt_rgba)],
        0,
        DebugView::Albedo,
    );
    let (alb_on, _, _, _) = render_styl(
        "s_gon",
        Some(mat_grain_on),
        vec![tex_base, solid_layer(MESH_TEX_SIZE, tilt_rgba)],
        0,
        DebugView::Albedo,
    );
    let spread = |rgba: &[u8]| -> u8 {
        let p = quad_patch_rgba8(rgba, W, H, 16);
        let lo = p.iter().map(|c| c[0]).min().unwrap();
        let hi = p.iter().map(|c| c[0]).max().unwrap();
        hi - lo
    };
    assert_eq!(spread(&alb_off), 0, "grain=off must produce zero per-pixel spread");
    assert!(spread(&alb_on) > 1, "grain=on must produce per-pixel spread > 1 level, got {}", spread(&alb_on));
}

/// Test 7: upscaling LOD bias sharpens authored maps at half render height and matches at native.
#[test]
fn upscaling_lod_bias_sharpens_authored_maps() {
    let Some(ctx) = gpu_context_or_skip("upscaling_lod_bias_sharpens_authored_maps") else { return };
    // Long 5-cell corridor so the checker quad sits far enough to sample mip ~2 at Performance.
    let mut b = WorldBuilder::new();
    let room = b.euclidean_room(5, 1, 0.0, 2.4, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, false, 0);
    let world = b.finish(LevelMeta {
        sky: SkySettings { enabled: false, ..SkySettings::default() },
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let checker = checker_layer(MESH_TEX_SIZE, 2, [220, 220, 220, 255], [40, 40, 40, 255]);

    let measure_stddev = |authored: bool, preset: QualityPreset| -> f32 {
        let mut reg = AssetRegistry::empty();
        let mat = if authored {
            Some(MeshMaterial {
                name: "chk".into(),
                base_layer: 0,
                roughness: 0.85,
                metallic: 0.0,
                authored: true,
                grain: GrainMode::Off,
                ..MeshMaterial::default()
            })
        } else {
            None
        };
        let mesh = build_quad_mesh(
            "chk",
            1.6,
            [1.0; 4],
            0,
            0.85,
            0.0,
            UPRIGHT_UVS,
            vec![checker.clone()],
            Vec::new(),
            Vec::new(),
            mat,
        );
        reg.add_mesh(mesh, false).unwrap();
        let frame = reg.build_gpu_frame(
            &world,
            &[MeshPlacement {
                mesh_id: "chk",
                pose: Pose::new(room.at(4, 0), 0.7, 0.5, 0.0),
                z_offset: 0.3,
                scale: 1.0,
                ..Default::default()
            }],
        );
        let cfg = RenderConfig {
            shading: ShadingModel::Stylised,
            upscale_mode: UpscaleMode::TsrRcas,
            quality_preset: preset,
            output_size: (640, 360),
            quality: RayQuality::Off,
            ..RenderConfig::default()
        };
        let mut r = renderer_for(&ctx, cfg);
        r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(&world, &LightBake::flat(world.len(), 0.9)));
        r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);
        let cam = center_camera(room.at(0, 0), 0.25, 1.1);
        let _ = render_frames(&ctx, &mut r, 1, |reset| FrameScene {
            world: Some(&world),
            camera: cam,
            meshes: Some(&frame),
            sky: world.meta.sky,
            fog_density: 0.0,
            reset_history: reset,
            ..FrameScene::default()
        });
        let lt = read_light_targets(&ctx, &r);
        let half = (lt.height / 14).max(8);
        std_dev_luminance_linear(&center_patch_linear(&lt.albedo_rough, lt.width, lt.height, half))
    };

    let perf_auth = measure_stddev(true, QualityPreset::Performance);
    let perf_plain = measure_stddev(false, QualityPreset::Performance);
    assert!(
        perf_auth >= perf_plain * 1.30,
        "at Performance preset authored checker stddev ({perf_auth:.5}) must be >= 1.3x non-authored ({perf_plain:.5})"
    );

    let nat_auth = measure_stddev(true, QualityPreset::NativeAA);
    let nat_plain = measure_stddev(false, QualityPreset::NativeAA);
    assert!(
        rel_error(nat_auth, nat_plain) <= 0.02,
        "at Native preset authored ({nat_auth:.5}) and non-authored ({nat_plain:.5}) must agree within 2%"
    );
}

/// Test 8: Toksvig widens roughness on mip-averaged normal bumps so distant bumps do not sparkle.
#[test]
fn toksvig_keeps_distant_bumps_from_sparkling() {
    let Some(ctx) = physical_context_or_skip("toksvig_keeps_distant_bumps_from_sparkling") else { return };
    if manifold_render::large_mesh_texture_size_for(&ctx.device.limits()) < LARGE_MESH_TEX_SIZE {
        eprintln!("skipping toksvig_keeps_distant_bumps_from_sparkling: device lacks 1024 mesh textures");
        return;
    }

    let mut b = WorldBuilder::new();
    let room = b.euclidean_room(6, 1, 0.0, 2.4, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, false, 0);
    let world = b.finish(LevelMeta {
        sky: SkySettings { enabled: false, ..SkySettings::default() },
        fog_density: 0.0,
        ..LevelMeta::default()
    });

    let ang = 40.0f32.to_radians();
    let left_n = encode_normal_rgba(ang.sin(), 0.0, ang.cos());
    let right_n = encode_normal_rgba(-ang.sin(), 0.0, ang.cos());
    let flat_n = encode_normal_rgba(0.0, 0.0, 1.0);
    let side = LARGE_MESH_TEX_SIZE as usize;
    let mut striped_1024 = Vec::with_capacity(LARGE_MESH_TEX_BYTES);
    for _y in 0..side {
        for x in 0..side {
            striped_1024.extend_from_slice(if x % 2 == 0 { &left_n } else { &right_n });
        }
    }
    let flat_1024 = solid_layer(LARGE_MESH_TEX_SIZE, flat_n);

    let make_reg = |layer_1024: Vec<u8>| -> AssetRegistry {
        let mut reg = AssetRegistry::empty();
        let mat = MeshMaterial {
            name: "tok".into(),
            normal_layer: MeshTexClass::Large.word(0),
            roughness: 0.1,
            metallic: 0.0,
            ..MeshMaterial::default()
        };
        let mesh = build_quad_mesh(
            "tok",
            0.8,
            [0.05, 0.05, 0.05, 1.0],
            NO_MESH_TEX,
            0.1,
            0.0,
            UPRIGHT_UVS,
            Vec::new(),
            vec![layer_1024],
            Vec::new(),
            Some(mat),
        );
        reg.add_mesh(mesh, false).unwrap();
        reg
    };
    let reg_striped = make_reg(striped_1024);
    let reg_flat = make_reg(flat_1024);

    // Far view: 5 cells away so the 1024 normal layer samples several mips down.
    let quad_z = 0.6;
    let mid_z = quad_z + 0.4;
    let p_far = MeshPlacement {
        mesh_id: "tok",
        pose: Pose::new(room.at(5, 0), 0.7, 0.5, 0.0),
        z_offset: quad_z,
        scale: 1.0,
        ..Default::default()
    };
    let cam_far = center_camera(room.at(0, 0), 0.25, mid_z);
    // Small light right on the camera-to-quad axis so the highlight lands squarely on the quad center.
    let light_far = point_light(room.at(5, 0), [0.25, 0.5, mid_z], 4.0);
    let (lin_s, rw, rh) = render_physical_quad(
        &ctx,
        &world,
        0.0,
        &reg_striped,
        std::slice::from_ref(&p_far),
        cam_far,
        &[light_far],
        TEST_EV100,
        RayQuality::Low,
    );
    let (lin_f, _, _) = render_physical_quad(
        &ctx,
        &world,
        0.0,
        &reg_flat,
        &[p_far],
        cam_far,
        &[light_far],
        TEST_EV100,
        RayQuality::Low,
    );
    let peak_s = max_luminance(&center_patch_linear(&lin_s, rw, rh, 12));
    let peak_f = max_luminance(&center_patch_linear(&lin_f, rw, rh, 12));
    assert!(peak_f > 0.05, "expected visible specular highlight on flat quad, got {peak_f}");
    assert!(
        peak_s <= peak_f * 0.50,
        "Toksvig must damp distant striped specular peak ({peak_s:.5}) to <= 0.5x flat ({peak_f:.5})"
    );

    // Close view (level 0): off-axis light shows stripes on the striped quad while flat stays uniform.
    let p_near = MeshPlacement {
        mesh_id: "tok",
        pose: Pose::new(room.at(0, 0), 0.70, 0.5, 0.0),
        z_offset: quad_z,
        scale: 1.0,
        ..Default::default()
    };
    let cam_near = center_camera(room.at(0, 0), 0.66, mid_z);
    let light_near = point_light(room.at(0, 0), [0.40, 0.5 - 0.35, mid_z], 3.0);
    let (lin_ns, _, _) = render_physical_quad(
        &ctx,
        &world,
        0.0,
        &reg_striped,
        std::slice::from_ref(&p_near),
        cam_near,
        &[light_near],
        TEST_EV100,
        RayQuality::Low,
    );
    let (lin_nf, _, _) = render_physical_quad(
        &ctx,
        &world,
        0.0,
        &reg_flat,
        &[p_near],
        cam_near,
        &[light_near],
        TEST_EV100,
        RayQuality::Low,
    );
    let sd_ns = std_dev_luminance_linear(&center_patch_linear(&lin_ns, rw, rh, 24));
    let sd_nf = std_dev_luminance_linear(&center_patch_linear(&lin_nf, rw, rh, 24));
    assert!(
        sd_ns > sd_nf * 1.5,
        "close up at level 0 the striped quad must show stripe contrast (striped sd={sd_ns:.5}, flat sd={sd_nf:.5})"
    );
}

/// Test 9: 2048-class base colour layer renders in both stylised and physical modes without grain.
#[test]
fn class_2048_base_colour_is_textured_in_both_models() {
    let Some(ctx) = physical_context_or_skip("class_2048_base_colour_is_textured_in_both_models") else { return };
    let (world, cell) = closed_room_world();
    let mid_z = QUAD_Z + QUAD_SIZE * 0.5;
    let cam = center_camera(cell, CAM_X, mid_z);
    let colour = [140u8, 175, 115, 255];

    let mut reg = AssetRegistry::empty();
    let huge_layer = solid_layer(HUGE_MESH_TEX_SIZE, colour);
    assert_eq!(huge_layer.len(), HUGE_MESH_TEX_BYTES);
    let mesh = build_quad_mesh(
        "huge_quad",
        QUAD_SIZE,
        [1.0; 4],
        MeshTexClass::Huge.word(0),
        0.7,
        0.0,
        UPRIGHT_UVS,
        Vec::new(),
        Vec::new(),
        vec![huge_layer],
        None,
    );
    reg.add_mesh(mesh, false).unwrap();
    let frame = reg.build_gpu_frame(
        &world,
        &[MeshPlacement {
            mesh_id: "huge_quad",
            pose: Pose::new(cell, QUAD_X, 0.5, 0.0),
            z_offset: QUAD_Z,
            scale: 1.0,
            ..Default::default()
        }],
    );

    for shading in [ShadingModel::Stylised, ShadingModel::Physical] {
        let cfg = RenderConfig {
            shading,
            debug_view: DebugView::Albedo,
            upscale_mode: UpscaleMode::Bilinear,
            output_size: (W, H),
            quality: RayQuality::Low,
            ..RenderConfig::default()
        };
        let mut r = renderer_for(&ctx, cfg);
        r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(&world, &LightBake::flat(world.len(), 0.5)));
        r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);
        let rgba = render_frames(&ctx, &mut r, 1, |reset| FrameScene {
            world: Some(&world),
            camera: cam,
            meshes: Some(&frame),
            sky: world.meta.sky,
            fog_density: 0.0,
            post: manual_exposure(DEFAULT_PHYSICAL_EV100),
            reset_history: reset,
            ..FrameScene::default()
        });
        let patch = quad_patch_rgba8(&rgba, W, H, 16);
        for c in 0..3 {
            let vals: Vec<u8> = patch.iter().map(|p| p[c]).collect();
            let mean = vals.iter().map(|&v| v as f32).sum::<f32>() / vals.len() as f32;
            let spread = *vals.iter().max().unwrap() - *vals.iter().min().unwrap();
            let expect = colour[c] as f32;
            assert!(rel_error(mean, expect) <= 0.03, "{shading:?} ch {c}: mean {mean:.2} vs expected {expect:.2}");
            assert!(spread <= 1, "{shading:?} ch {c}: expected textured 2048 quad grain spread <= 1, got {spread}");
        }
    }
}

/// Test 10: degenerate UVs (all equal) produce finite pixels matching an unmapped triangle within 2%.
#[test]
fn no_nans_from_degenerate_uvs() {
    let Some(ctx) = physical_context_or_skip("no_nans_from_degenerate_uvs") else { return };
    let (world, cell) = closed_room_world();
    let mid_z = QUAD_Z + QUAD_SIZE * 0.5;
    let cam = center_camera(cell, CAM_X, mid_z);
    let light = point_light(cell, [QUAD_X - 0.30, 0.5 - 0.40, mid_z + 0.2], 3.0);
    let ang = 30.0f32.to_radians();

    let render_case = |id: &str, with_normal: bool, uvs: [[f32; 2]; 4]| -> Vec<[f32; 4]> {
        let mut reg = AssetRegistry::empty();
        let (texs, norm_layer) = if with_normal {
            (vec![solid_layer(MESH_TEX_SIZE, encode_normal_rgba(ang.sin(), 0.0, ang.cos()))], 0)
        } else {
            (Vec::new(), NO_MESH_TEX)
        };
        let mat = MeshMaterial {
            name: id.into(),
            normal_layer: norm_layer,
            roughness: 0.75,
            metallic: 0.0,
            ..MeshMaterial::default()
        };
        let mesh = build_quad_mesh(
            id,
            QUAD_SIZE,
            [0.75, 0.75, 0.75, 1.0],
            NO_MESH_TEX,
            0.75,
            0.0,
            uvs,
            texs,
            Vec::new(),
            Vec::new(),
            Some(mat),
        );
        reg.add_mesh(mesh, false).unwrap();
        let p = MeshPlacement {
            mesh_id: id,
            pose: Pose::new(cell, QUAD_X, 0.5, 0.0),
            z_offset: QUAD_Z,
            scale: 1.0,
            ..Default::default()
        };
        let (lin, rw, rh) =
            render_physical_quad(&ctx, &world, 0.0, &reg, &[p], cam, &[light], TEST_EV100, RayQuality::Low);
        center_patch_linear(&lin, rw, rh, 24)
    };

    let degen_uvs = [[0.5, 0.5]; 4];
    let patch_degen = render_case("degen_nm", true, degen_uvs);
    let patch_plain = render_case("plain_nm", false, UPRIGHT_UVS);

    for (i, &[r, g, b, _]) in patch_degen.iter().enumerate() {
        assert!(r.is_finite() && g.is_finite() && b.is_finite(), "non-finite pixel at {i}: [{r}, {g}, {b}]");
    }
    let m_degen = mean_luminance(&patch_degen);
    let m_plain = mean_luminance(&patch_plain);
    assert!(m_plain > 0.01, "expected visible lighting on plain quad, got {m_plain}");
    assert!(
        rel_error(m_degen, m_plain) <= 0.02,
        "degenerate-UV normal-mapped quad ({m_degen:.5}) must match unmapped ({m_plain:.5}) within 2%"
    );
}

/// Verification helper: renders a physical 2560x1440 Performance High shot of a mapped scene (normal,
/// ORM, emissive, and 2048 base layers) for visual inspection and times 300 frames of its light pass.
#[test]
#[ignore = "R14 visual shot & mapped-scene light-pass timing; run in --release with -- --ignored --nocapture"]
fn r14_mapped_scene_shot_and_timing() {
    let Some(ctx) = physical_context_or_skip("r14_mapped_scene_shot_and_timing") else { return };
    let mut b = WorldBuilder::new();
    let room = b.euclidean_room(3, 3, 0.0, 2.2, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, false, 0);
    let world = b.finish(LevelMeta {
        sky: SkySettings { enabled: false, ..SkySettings::default() },
        fog_density: 0.0,
        ..LevelMeta::default()
    });

    // Build a procedural beveled-tile normal map (OpenGL +Y up), checker ORM, and border emissive map.
    let side = MESH_TEX_SIZE as usize;
    let mut base_256 = Vec::with_capacity(MESH_TEX_BYTES);
    let mut norm_256 = Vec::with_capacity(MESH_TEX_BYTES);
    let mut orm_256 = Vec::with_capacity(MESH_TEX_BYTES);
    let mut emit_256 = Vec::with_capacity(MESH_TEX_BYTES);
    for y in 0..side {
        for x in 0..side {
            let tx = (x % 64) as f32 / 64.0;
            let ty = (y % 64) as f32 / 64.0;
            let tile_alt = ((x / 64) + (y / 64)) % 2 == 0;
            // Warm brushed terracotta & slate tiles.
            let base = if tile_alt { [186, 132, 96, 255] } else { [112, 134, 152, 255] };
            base_256.extend_from_slice(&base);
            // Beveled edges: tilt outward along +u/-u and image up/down.
            let nx = if tx < 0.14 {
                -0.55
            } else if tx > 0.86 {
                0.55
            } else {
                0.0
            };
            let ny = if ty < 0.14 {
                0.55
            } else if ty > 0.86 {
                -0.55
            } else {
                0.0
            };
            let nz = (1.0f32 - nx * nx - ny * ny).max(0.1).sqrt();
            norm_256.extend_from_slice(&encode_normal_rgba(nx, ny, nz));
            // Alternating rough matte vs smooth metallic tiles.
            let (occ, rgh, met) = if tile_alt { (230u8, 185u8, 16u8) } else { (255u8, 46u8, 225u8) };
            orm_256.extend_from_slice(&[occ, rgh, met, 255]);
            // Thin glowing amber inlay strips along the center of each tile.
            let glow = (tx - 0.5).abs() < 0.04 && (ty - 0.5).abs() < 0.25;
            emit_256.extend_from_slice(if glow { &[255, 200, 90, 255] } else { &[0, 0, 0, 255] });
        }
    }

    let mut reg = AssetRegistry::empty();
    let mat_mapped = MeshMaterial {
        name: "mapped_tiles".into(),
        base_layer: 0,
        normal_layer: 1,
        orm_layer: 2,
        emissive_layer: 3,
        emissive: [0.004, 0.0028, 0.0012],
        normal_scale: 1.0,
        roughness: 1.0,
        metallic: 1.0,
        occlusion_strength: 1.0,
        authored: true,
        ..MeshMaterial::default()
    };
    let panel = build_quad_mesh(
        "mapped_panel",
        1.2,
        [1.0; 4],
        0,
        1.0,
        1.0,
        UPRIGHT_UVS,
        vec![base_256.clone(), norm_256.clone(), orm_256.clone(), emit_256.clone()],
        Vec::new(),
        Vec::new(),
        Some(mat_mapped.clone()),
    );
    reg.add_mesh(panel, false).unwrap();

    // Second mesh: mapped sphere (all 4 maps).
    let mut pb_s = PartBuilder::new(0);
    pb_s.set_texture(0);
    pb_s.add_uv_sphere([0.0, 0.0, 0.35], 0.35, 20, 32, [1.0; 4], 1.0, 0.0);
    let mut sp_part = pb_s.finish();
    sp_part.surface.material = 1;
    let sphere = MeshAsset::finish_full(
        "mapped_sphere",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        single_root(),
        vec![sp_part],
        Vec::new(),
        vec![base_256, norm_256, orm_256, emit_256],
        0.7,
    )
    .with_materials(vec![mat_mapped]);
    reg.add_mesh(sphere, false).unwrap();

    let placements = [
        MeshPlacement {
            mesh_id: "mapped_panel",
            pose: Pose::new(room.at(2, 1), 0.35, 0.5, 0.0),
            z_offset: 0.25,
            scale: 1.0,
            ..Default::default()
        },
        MeshPlacement {
            mesh_id: "mapped_sphere",
            pose: Pose::new(room.at(1, 1), 0.85, 0.85, 0.4),
            z_offset: 0.0,
            scale: 1.0,
            ..Default::default()
        },
    ];
    let frame = reg.build_gpu_frame(&world, &placements);

    let lights = [
        point_light(room.at(1, 1), [0.45, 0.15, 1.35], 3.5),
        point_light(room.at(1, 1), [0.35, 0.90, 0.75], 1.8),
    ];
    let cam = Camera {
        cell: room.at(0, 1),
        pos: [0.35, 0.50, 0.90],
        yaw: 0.0,
        pitch: -0.05,
        fov_y: 55.0f32.to_radians(),
        ..Camera::default()
    };
    let cfg = RenderConfig {
        shading: ShadingModel::Physical,
        upscale_mode: UpscaleMode::TsrRcas,
        quality_preset: QualityPreset::Performance,
        output_size: (2560, 1440),
        quality: RayQuality::High,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(&ctx, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(&world, &LightBake::flat(world.len(), 0.25)));
    r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);
    r.set_gpu_timing(true);
    let post = manual_exposure(manifold_render::EV100_UNITY);

    // 64 warmup frames + 300 timed frames.
    let mut samples = Vec::with_capacity(300);
    let mut last_rgba = Vec::new();
    for i in 0..364u32 {
        let scene = FrameScene {
            world: Some(&world),
            camera: cam,
            meshes: Some(&frame),
            dynamic_lights: &lights,
            sky: world.meta.sky,
            fog_density: 0.0,
            post,
            reset_history: i == 0,
            ..FrameScene::default()
        };
        let (rgba, _, _) = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
        if i >= 64
            && let Some(t) = r.gpu_pass_ms()
        {
            samples.push(t.clone());
        }
        if i == 363 {
            last_rgba = rgba;
        }
    }
    let summary = manifold_render::summarize_pass_timings(&samples);
    println!("R14 mapped scene (2560x1440 Performance High, physical, {} samples):", samples.len());
    for (id, st) in &summary.passes {
        println!("  {:<12}: median {:.3} ms  p90 {:.3} ms", id.name(), st.median, st.p90);
    }
    if let Some(out_path) = std::env::var_os("R14_SHOT_OUT") {
        let out_path = std::path::PathBuf::from(out_path);
        if let Some(parent) = out_path.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        let img = manifold_assets::AtlasImage { width: 2560, height: 1440, rgba: last_rgba };
        std::fs::write(&out_path, img.encode_png().unwrap()).unwrap();
        println!("wrote shot: {}", out_path.display());
    }
}
