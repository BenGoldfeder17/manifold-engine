//! Stage C R79: Denoiser & reconstructor quantitative validation and tuning harness
//! against realism demo Checks 3, 4, and 8 (`docs/ARCHITECTURE.md`, "Realism demo checks") on procedural / realism-kit scenes (zero stock content).

#![forbid(unsafe_code)]

mod denoise_common;

use manifold_assets::realism_kit::calibration::{build_chrome_sphere, build_contact_box, build_emissive_fixture};
use manifold_assets::realism_kit::gltf_writer::write_glb;
use manifold_assets::realism_kit::surfaces::{SurfaceKind, build_surface};
use manifold_assets::realism_kit::trees::{TreeParams, grow_tree, tree_scene};
use manifold_assets::realism_kit::{KitGroup, KitProfile, group_rng};
use manifold_assets::starter::MeshPlacement;
use manifold_assets::{
    AssetRegistry, AtlasImage, CoordSpace, MaterialOverride, MeshAsset, MeshImportOptions, MeshNode, NO_MESH_TEX,
    NormalConvention, PartBuilder,
};
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::{EYE, mat};
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{EdgeKind, GeometryMode, LevelMeta, Light, Pose, SkyModel, SkySettings, World};
use manifold_light::{BakeConfig, bake};
use manifold_render::device::GpuContext;
use manifold_render::reference::{CompareInput, hf_energy, mare_box3};
use manifold_render::test_support::{manual_exposure, physical_context_or_skip, read_resolved_linear, renderer_for};
use manifold_render::{
    Denoise, DenoiseTuning, DynamicLightInput, FrameScene, GBufferSample, LightShape, LightUnits, PassId,
    QualityPreset, RayQuality, RenderConfig, Renderer, ShadingModel, UpscaleMode,
};

const W: u32 = 192;
const H: u32 = 108;

const MAT_OAK: u8 = 140;
const MAT_BRICK_KIT: u8 = 141;
const MAT_GRAVEL_KIT: u8 = 142;
const MAT_CONCRETE_KIT: u8 = 143;

fn dir_from_el_az(el_deg: f32, az_deg: f32) -> [f32; 3] {
    let el = el_deg.to_radians();
    let az = az_deg.to_radians();
    [el.cos() * az.cos(), el.cos() * az.sin(), el.sin()]
}

fn luma4(c: [f32; 4]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

fn luma3(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

fn is_lit(s: &GBufferSample) -> bool {
    s.surf >= 2 && s.surf != 12
}

fn percentile(sorted: &[f32], q: f64) -> f32 {
    if sorted.is_empty() {
        return f32::NAN;
    }
    let idx = ((sorted.len() - 1) as f64 * q.clamp(0.0, 1.0)).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn sample_bilinear(img: &[f32], w: usize, h: usize, px: f32, py: f32) -> f32 {
    let u = px - 0.5;
    let v = py - 0.5;
    let x0 = u.floor() as i32;
    let y0 = v.floor() as i32;
    let fx = u - x0 as f32;
    let fy = v - y0 as f32;
    let at = |x: i32, y: i32| -> f32 {
        let cx = x.clamp(0, w as i32 - 1) as usize;
        let cy = y.clamp(0, h as i32 - 1) as usize;
        img[cy * w + cx]
    };
    let a = at(x0, y0) * (1.0 - fx) + at(x0 + 1, y0) * fx;
    let b = at(x0, y0 + 1) * (1.0 - fx) + at(x0 + 1, y0 + 1) * fx;
    a * (1.0 - fy) + b * fy
}

fn surface_to_override(kind: SurfaceKind, size: u32, seed: u32, rough_scale: f32) -> MaterialOverride {
    let set = build_surface(kind, size, seed).expect("build kit surface");
    let mut orm = set.orm;
    if (rough_scale - 1.0).abs() > 1.0e-4 {
        for px in orm.as_chunks_mut::<4>().0 {
            let r = (px[1] as f32 / 255.0 * rough_scale).clamp(0.04, 1.0);
            px[1] = (r * 255.0).round() as u8;
        }
    }
    let mut ov = MaterialOverride::new(AtlasImage { width: size, height: size, rgba: set.albedo });
    ov.normal = Some(AtlasImage { width: size, height: size, rgba: set.normal });
    ov.orm = Some(AtlasImage { width: size, height: size, rgba: orm });
    ov.normal_convention = NormalConvention::OpenGl;
    ov.image_upright = true;
    ov.world_uv = true;
    ov.scale = kind.tile_m() * 0.5;
    ov
}

fn import_kit_glb(reg: &mut AssetRegistry, id: &str, scene: &manifold_assets::realism_kit::gltf_writer::KitScene) {
    let glb = write_glb(scene).expect("write kit glb");
    let opts = MeshImportOptions::real_scale().keep_origin();
    reg.import_gltf_bytes(id, &glb, &opts, true).expect("import kit glb");
}

fn build_box_asset(id: &str, half_xy: [f32; 2], height: f32, rgba: [f32; 4], rough: f32) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.set_texture(NO_MESH_TEX);
    pb.set_metallic(0.0);
    pb.add_box([-half_xy[0], -half_xy[1], 0.0], [half_xy[0], half_xy[1], height], rgba, rough, 0.0);
    let root = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish_full(
        id,
        "r79",
        "r79 box",
        CoordSpace::ManifoldZUp,
        root,
        vec![pb.finish()],
        Vec::new(),
        Vec::new(),
        height,
    )
}

fn build_table_asset(id: &str) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.set_texture(NO_MESH_TEX);
    pb.set_metallic(0.0);
    // Tabletop casting a soft shadow from the overhead area light + 4 thin legs.
    pb.add_box([-0.32, -0.22, 0.42], [0.32, 0.22, 0.48], [0.55, 0.42, 0.30, 1.0], 0.55, 0.0);
    for sx in [-0.27f32, 0.27] {
        for sy in [-0.17f32, 0.17] {
            pb.add_box([sx - 0.03, sy - 0.03, 0.0], [sx + 0.03, sy + 0.03, 0.42], [0.38, 0.28, 0.20, 1.0], 0.7, 0.0);
        }
    }
    let root = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish_full(
        id,
        "r79",
        "r79 table",
        CoordSpace::ManifoldZUp,
        root,
        vec![pb.finish()],
        Vec::new(),
        Vec::new(),
        0.48,
    )
}

/// Lit interior (4x6) opening via window & doorway onto an open-sky courtyard (4x6), with:
/// - semi-gloss kit oak floor (roughness ~0.42) so both diffuse & rough specular filters run,
/// - shadowed dynamic rect area light + shadowed spot light + ceiling luminaire (multi-light RIS),
/// - multi-bounce probes,
/// - 0.15-cell kit contact box resting on the floor in shade + shadow-casting table + chrome sphere.
struct InteriorScene {
    world: World,
    cells: Vec<manifold_core::gpu::GpuCell>,
    reg: AssetRegistry,
    mesh_frame: manifold_assets::MeshGpuFrame,
    dyn_lights: Vec<DynamicLightInput>,
    sky: SkySettings,
    cam_static: Camera,
    cam_contact: Camera,
    contact_cell: u32,
    contact_xy: [f32; 2],
}

fn build_interior_scene() -> InteriorScene {
    let sky = SkySettings {
        enabled: true,
        model: SkyModel::Physical,
        sun_dir: dir_from_el_az(35.0, 15.0),
        sun_illuminance_lux: 100_000.0,
        ..SkySettings::default()
    };

    let mut wb = WorldBuilder::new();
    let room = wb.euclidean_room(4, 6, 0.0, 1.5, MAT_OAK, MAT_CONCRETE_KIT, mat::CEIL_TILE, false, 0);
    let yard = wb.euclidean_room(4, 6, 0.0, 6.0, MAT_GRAVEL_KIT, MAT_BRICK_KIT, mat::SKY, true, 0);
    wb.open_boundary(&yard);
    // East wall of room joins west wall of yard: doorway at y=2, window at y=3 and y=4.
    wb.link(room.at(3, 2), 0, yard.at(0, 2), 2, EdgeKind::Door);
    wb.link(room.at(3, 3), 0, yard.at(0, 3), 2, EdgeKind::Window);
    wb.link(room.at(3, 4), 0, yard.at(0, 4), 2, EdgeKind::Window);
    // One baked ceiling luminaire in the back half of the room (RIS combines it with dynamic lights).
    wb.cell_mut(room.at(1, 2)).light = Light::On;
    // Matte concrete pad under the contact box so near-field diffuse contact occlusion is crisp and measurable.
    let contact_cell = room.at(1, 3);
    let contact_xy = [0.50f32, 0.50];
    wb.cell_mut(contact_cell).floor_mat = MAT_CONCRETE_KIT;

    let world = wb.finish(LevelMeta {
        name: "r79_interior".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky,
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let baked = bake(&world, &BakeConfig::default());
    let cells = pack_cells(&world, &baked);

    let mut reg = AssetRegistry::empty();
    // Kit oak planks at their native authored roughness (~0.42: semi-gloss wood, >= spec_min_rough).
    reg.set_material_override(MAT_OAK, surface_to_override(SurfaceKind::OakPlanks, 128, 101, 1.0)).unwrap();
    reg.set_material_override(MAT_BRICK_KIT, surface_to_override(SurfaceKind::Brick, 128, 102, 1.0)).unwrap();
    reg.set_material_override(MAT_GRAVEL_KIT, surface_to_override(SurfaceKind::GravelSoil, 128, 103, 1.0)).unwrap();
    reg.set_material_override(MAT_CONCRETE_KIT, surface_to_override(SurfaceKind::Concrete, 128, 104, 1.0)).unwrap();

    import_kit_glb(&mut reg, "kit_contact_box", &build_contact_box());
    import_kit_glb(&mut reg, "kit_chrome_sphere", &build_chrome_sphere());
    let (fix_scene, _) = build_emissive_fixture();
    import_kit_glb(&mut reg, "kit_emissive_fixture", &fix_scene);
    reg.add_mesh(build_table_asset("r79_table"), false).unwrap();

    // Contact box cell and floor position set above.

    let placements = vec![
        // 0.15-cell contact box slightly lifted (0.02 cells) on the shaded interior floor for contact occlusion.
        MeshPlacement {
            mesh_id: "kit_contact_box",
            pose: Pose::new(contact_cell, contact_xy[0], contact_xy[1], 0.0),
            z_offset: 0.02,
            scale: 1.0,
            ..Default::default()
        },
        // Table casting a soft area-light penumbra onto the semi-gloss floor.
        MeshPlacement {
            mesh_id: "r79_table",
            pose: Pose::new(room.at(2, 2), 0.50, 0.50, 0.25),
            z_offset: 0.0,
            scale: 1.0,
            ..Default::default()
        },
        // Chrome sphere for sharp specular reflections.
        MeshPlacement {
            mesh_id: "kit_chrome_sphere",
            pose: Pose::new(room.at(2, 4), 0.45, 0.45, 0.0),
            z_offset: 0.0,
            scale: 1.0,
            ..Default::default()
        },
        // Emissive ceiling fixture mounted at z = 1.49.
        MeshPlacement {
            mesh_id: "kit_emissive_fixture",
            pose: Pose::new(room.at(2, 3), 0.50, 0.50, 0.0),
            z_offset: 1.49,
            scale: 1.0,
            ..Default::default()
        },
    ];
    let mesh_frame = reg.build_gpu_frame(&world, &placements);

    let dyn_lights = vec![
        // Warm shadowed Rect area light over the table.
        DynamicLightInput {
            cell: room.at(2, 2),
            pos: [0.50, 0.50, 1.38],
            color: [1.0, 0.92, 0.80],
            intensity: 5500.0,
            radius: 10.0,
            spot_dir: [0.0, 0.0, -1.0],
            shape: LightShape::Rect,
            units: LightUnits::Lumens,
            half_size: [0.32, 0.22],
            casts_shadow: true,
            ..DynamicLightInput::default()
        },
        // Cool shadowed spotlight angled across the table and far floor (leaving the contact box at (1,3) in indirect shade).
        DynamicLightInput {
            cell: room.at(2, 4),
            pos: [0.65, 0.75, 1.32],
            color: [0.85, 0.93, 1.0],
            intensity: 2400.0,
            radius: 10.0,
            spot_dir: [0.05, -0.55, -0.83],
            spot_cos: 0.72,
            shape: LightShape::Disc,
            units: LightUnits::Candela,
            half_size: [0.12, 0.12],
            casts_shadow: true,
            ..DynamicLightInput::default()
        },
    ];

    // Wide interior shot seeing the oak floor, table shadow, contact box, chrome sphere, and sunlit window.
    let cam_static = Camera {
        cell: room.at(0, 1),
        pos: [0.35, 0.45, EYE],
        yaw: 0.62,
        pitch: -0.18,
        fov_y: 65.0_f32.to_radians(),
        ..Camera::default()
    };

    // Closer oblique view centered on the 0.15-cell contact box and surrounding floor in cell (1, 3).
    let cam_contact = Camera {
        cell: room.at(1, 3),
        pos: [0.10, 0.50, 0.34],
        yaw: 0.0,
        pitch: -34.0_f32.to_radians(),
        fov_y: 58.0_f32.to_radians(),
        ..Camera::default()
    };

    InteriorScene { world, cells, reg, mesh_frame, dyn_lights, sky, cam_static, cam_contact, contact_cell, contact_xy }
}

/// Outdoor alpha-cut foliage canopy under 35 deg physical sun using realism_kit Quick trees.
struct FoliageScene {
    world: World,
    cells: Vec<manifold_core::gpu::GpuCell>,
    reg: AssetRegistry,
    mesh_frame: manifold_assets::MeshGpuFrame,
    sky: SkySettings,
    camera: Camera,
}

fn build_foliage_scene() -> FoliageScene {
    let sky = SkySettings {
        enabled: true,
        model: SkyModel::Physical,
        sun_dir: dir_from_el_az(35.0, 28.0),
        sun_illuminance_lux: 100_000.0,
        ..SkySettings::default()
    };

    let mut wb = WorldBuilder::new();
    let yard = wb.euclidean_room(12, 12, 0.0, 6.0, MAT_GRAVEL_KIT, MAT_BRICK_KIT, mat::SKY, true, 0);
    wb.open_boundary(&yard);
    let world = wb.finish(LevelMeta {
        name: "r79_foliage".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky,
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let cells = pack_cells(&world, &LightBake::flat(world.len(), 0.0));

    let mut reg = AssetRegistry::empty();
    reg.set_material_override(MAT_GRAVEL_KIT, surface_to_override(SurfaceKind::GravelSoil, 128, 201, 1.0)).unwrap();
    reg.set_material_override(MAT_BRICK_KIT, surface_to_override(SurfaceKind::Brick, 128, 202, 1.0)).unwrap();

    let mut trng = group_rng(7, KitGroup::Trees);
    for idx in 0..2u32 {
        let params = TreeParams::variant(KitProfile::Quick, idx, &mut trng);
        let tree = grow_tree(&params);
        let scene = tree_scene(&tree).expect("tree_scene");
        import_kit_glb(&mut reg, &params.name, &scene);
    }

    // Ring of 8 card trees overhead and in front of the camera so alpha-cut cards + dappled shadows dominate.
    let tree_spots: [(u32, u32, f32, f32, f32, &str); 8] = [
        (5, 5, 0.65, 0.35, 0.2, "kit_tree_00"),
        (6, 6, 0.35, 0.65, 1.4, "kit_tree_01"),
        (7, 5, 0.40, 0.45, 2.5, "kit_tree_00"),
        (7, 7, 0.55, 0.40, 3.8, "kit_tree_01"),
        (5, 7, 0.45, 0.60, 4.9, "kit_tree_00"),
        (8, 6, 0.50, 0.50, 0.9, "kit_tree_01"),
        (6, 4, 0.50, 0.50, 2.1, "kit_tree_00"),
        (6, 8, 0.50, 0.50, 5.4, "kit_tree_01"),
    ];
    let placements: Vec<MeshPlacement<'_>> = tree_spots
        .iter()
        .map(|&(gx, gy, fx, fy, yaw, id)| MeshPlacement {
            mesh_id: id,
            pose: Pose::new(yard.at(gx, gy), fx, fy, yaw),
            z_offset: 0.0,
            scale: 0.85,
            ..Default::default()
        })
        .collect();
    let mesh_frame = reg.build_gpu_frame(&world, &placements);

    // Under the canopy looking across trunks, sunlit ground patches, and overhead alpha-cut leaf cards.
    let camera = Camera {
        cell: yard.at(4, 6),
        pos: [0.40, 0.50, EYE],
        yaw: 0.05,
        pitch: 0.14,
        fov_y: 65.0_f32.to_radians(),
        ..Camera::default()
    };

    FoliageScene { world, cells, reg, mesh_frame, sky, camera }
}

/// Grazing-light normal-mapped kit brick wall for Check 8a (both grazing sun and grazing local light).
struct BrickDetailScene {
    world: World,
    cells: Vec<manifold_core::gpu::GpuCell>,
    reg: AssetRegistry,
    sky_sun: SkySettings,
    sky_dark: SkySettings,
    dyn_lights: Vec<DynamicLightInput>,
    camera: Camera,
}

fn build_brick_detail_scene() -> BrickDetailScene {
    // Grazing sun at 20 deg elevation, azimuth 72 deg (18 deg off the east wall's plane -> strong mortar relief).
    let sky_sun = SkySettings {
        enabled: true,
        model: SkyModel::Physical,
        sun_dir: dir_from_el_az(20.0, 108.0),
        sun_illuminance_lux: 100_000.0,
        ..SkySettings::default()
    };
    let sky_dark = SkySettings { enabled: false, ..SkySettings::default() };

    let mut wb = WorldBuilder::new();
    let yard = wb.euclidean_room(4, 4, 0.0, 6.0, MAT_CONCRETE_KIT, MAT_BRICK_KIT, mat::SKY, true, 0);
    // Open west/north/south boundaries so the low 20-deg grazing sun reaches the solid east brick wall unobstructed.
    wb.open_boundary(&yard);
    for y in 0..4u32 {
        let c = yard.at(3, y);
        wb.cell_mut(c).flags &= !manifold_core::consts::flag::OPEN_BOUNDARY_EDGE0;
        wb.set_kind(c, 0, EdgeKind::Wall);
    }
    let world = wb.finish(LevelMeta {
        name: "r79_brick_detail".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky: sky_sun,
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let cells = pack_cells(&world, &LightBake::flat(world.len(), 0.0));

    let mut reg = AssetRegistry::empty();
    reg.set_material_override(MAT_BRICK_KIT, surface_to_override(SurfaceKind::Brick, 256, 301, 1.0)).unwrap();
    reg.set_material_override(MAT_CONCRETE_KIT, surface_to_override(SurfaceKind::Concrete, 128, 302, 1.0)).unwrap();

    // Camera 0.22 cells (~44 cm) from the east brick wall (x = 1.0 of cell (3, 2)), facing +X.
    let camera = Camera {
        cell: yard.at(3, 2),
        pos: [0.78, 0.50, 0.85],
        yaw: 0.0,
        pitch: 0.0,
        fov_y: 55.0_f32.to_radians(),
        ..Camera::default()
    };

    // Raking local area light beside the brick wall so diffuse irradiance (diff_irrad) carries sharp mortar detail.
    let dyn_lights = vec![DynamicLightInput {
        cell: yard.at(3, 1),
        pos: [0.82, 0.85, 0.85],
        color: [1.0, 0.95, 0.88],
        intensity: 8000.0,
        radius: 8.0,
        spot_dir: [0.24, 0.97, 0.0],
        spot_cos: 0.25,
        shape: LightShape::Rect,
        units: LightUnits::Lumens,
        half_size: [0.10, 0.14],
        casts_shadow: true,
        ..DynamicLightInput::default()
    }];

    BrickDetailScene { world, cells, reg, sky_sun, sky_dark, dyn_lights, camera }
}

/// Outdoor courtyard with sharp building-vs-sky silhouettes for Check 8b (Performance vs NativeAA).
struct UpscaleCourtyardScene {
    world: World,
    cells: Vec<manifold_core::gpu::GpuCell>,
    reg: AssetRegistry,
    mesh_frame: manifold_assets::MeshGpuFrame,
    sky: SkySettings,
    camera: Camera,
}

fn build_upscale_courtyard_scene() -> UpscaleCourtyardScene {
    let sky = SkySettings {
        enabled: true,
        model: SkyModel::Physical,
        sun_dir: dir_from_el_az(35.0, 40.0),
        sun_illuminance_lux: 100_000.0,
        ..SkySettings::default()
    };

    let mut wb = WorldBuilder::new();
    let yard = wb.euclidean_room(12, 12, 0.0, 6.0, MAT_GRAVEL_KIT, MAT_BRICK_KIT, mat::SKY, true, 0);
    wb.open_boundary(&yard);
    // Keep north (y=11, edge 1) and east (x=11, edge 0) walls solid so 6-cell brick facades cut sharp
    // silhouettes against the bright open sky.
    for x in 0..12u32 {
        let c = yard.at(x, 11);
        wb.cell_mut(c).flags &= !(manifold_core::consts::flag::OPEN_BOUNDARY_EDGE0 << 1);
        wb.set_kind(c, 1, EdgeKind::Wall);
    }
    for y in 0..12u32 {
        let c = yard.at(11, y);
        wb.cell_mut(c).flags &= !manifold_core::consts::flag::OPEN_BOUNDARY_EDGE0;
        wb.set_kind(c, 0, EdgeKind::Wall);
    }

    let world = wb.finish(LevelMeta {
        name: "r79_upscale_courtyard".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky,
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let cells = pack_cells(&world, &LightBake::flat(world.len(), 0.0));

    let mut reg = AssetRegistry::empty();
    reg.set_material_override(MAT_GRAVEL_KIT, surface_to_override(SurfaceKind::GravelSoil, 128, 401, 1.0)).unwrap();
    reg.set_material_override(MAT_BRICK_KIT, surface_to_override(SurfaceKind::Brick, 256, 402, 1.0)).unwrap();

    let mut trng = group_rng(11, KitGroup::Trees);
    let tree_params = TreeParams::variant(KitProfile::Quick, 0, &mut trng);
    let tree = grow_tree(&tree_params);
    import_kit_glb(&mut reg, "kit_tree_00", &tree_scene(&tree).expect("tree_scene"));
    reg.add_mesh(build_box_asset("r79_crate", [0.35, 0.35], 0.65, [0.55, 0.45, 0.35, 1.0], 0.75), false).unwrap();

    let placements = vec![
        MeshPlacement {
            mesh_id: "kit_tree_00",
            pose: Pose::new(yard.at(7, 8), 0.5, 0.5, 0.4),
            scale: 0.75,
            ..Default::default()
        },
        MeshPlacement {
            mesh_id: "kit_tree_00",
            pose: Pose::new(yard.at(9, 6), 0.5, 0.5, 1.9),
            scale: 0.80,
            ..Default::default()
        },
        MeshPlacement {
            mesh_id: "kit_tree_00",
            pose: Pose::new(yard.at(6, 9), 0.4, 0.6, 3.1),
            scale: 0.70,
            ..Default::default()
        },
        MeshPlacement { mesh_id: "r79_crate", pose: Pose::new(yard.at(6, 6), 0.5, 0.5, 0.3), ..Default::default() },
        MeshPlacement { mesh_id: "r79_crate", pose: Pose::new(yard.at(8, 5), 0.3, 0.7, 1.1), ..Default::default() },
    ];
    let mesh_frame = reg.build_gpu_frame(&world, &placements);

    // Wide courtyard view with brick facade silhouettes against bright sky, trees, ground, and props.
    let camera = Camera {
        cell: yard.at(2, 2),
        pos: [0.5, 0.5, EYE],
        yaw: 0.78,
        pitch: 0.10,
        fov_y: 65.0_f32.to_radians(),
        ..Camera::default()
    };

    UpscaleCourtyardScene { world, cells, reg, mesh_frame, sky, camera }
}

fn make_phys_renderer(
    ctx: &GpuContext,
    cells: &[manifold_core::gpu::GpuCell],
    reg: &AssetRegistry,
    cfg: RenderConfig,
    tuning: DenoiseTuning,
) -> Renderer {
    let mut r = renderer_for(ctx, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, cells);
    if reg.has_material_overrides() {
        r.upload_material_overrides(&ctx.device, &ctx.queue, reg);
    }
    if !reg.meshes().is_empty() {
        r.upload_mesh_assets(&ctx.device, &ctx.queue, reg);
    }
    r.set_denoise_tuning(tuning);
    r
}

fn calibrate_ev(
    ctx: &GpuContext,
    r: &mut Renderer,
    world: &World,
    camera: Camera,
    sky: SkySettings,
    meshes: Option<&manifold_assets::MeshGpuFrame>,
    dyn_lights: &[DynamicLightInput],
) -> f32 {
    denoise_common::calibrated_ev100(|ev| {
        let scene = FrameScene {
            world: Some(world),
            camera,
            meshes,
            dynamic_lights: dyn_lights,
            sky,
            fog_density: 0.0,
            post: manual_exposure(ev),
            reset_history: true,
            ..FrameScene::default()
        };
        let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
        read_resolved_linear(ctx, r)
    })
}

#[derive(Clone, Copy)]
struct SceneView<'a> {
    world: &'a World,
    cells: &'a [manifold_core::gpu::GpuCell],
    reg: &'a AssetRegistry,
    meshes: Option<&'a manifold_assets::MeshGpuFrame>,
    dyn_lights: &'a [DynamicLightInput],
    sky: SkySettings,
    camera: Camera,
}

impl InteriorScene {
    fn view(&self, camera: Camera) -> SceneView<'_> {
        SceneView {
            world: &self.world,
            cells: &self.cells,
            reg: &self.reg,
            meshes: Some(&self.mesh_frame),
            dyn_lights: &self.dyn_lights,
            sky: self.sky,
            camera,
        }
    }
}

impl FoliageScene {
    fn view(&self) -> SceneView<'_> {
        SceneView {
            world: &self.world,
            cells: &self.cells,
            reg: &self.reg,
            meshes: Some(&self.mesh_frame),
            dyn_lights: &[],
            sky: self.sky,
            camera: self.camera,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct StabilityMetrics {
    median_cv: f32,
    p95_cv: f32,
    raw_median_cv: f32,
    lit_pixels: usize,
    non_finite: usize,
}

fn eval_static_stability(ctx: &GpuContext, view: SceneView<'_>, tuning: DenoiseTuning) -> StabilityMetrics {
    let base_cfg = RenderConfig {
        shading: ShadingModel::Physical,
        quality: RayQuality::High,
        denoise: Denoise::Filtered,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (W, H),
        ..RenderConfig::default()
    };

    let ev = {
        let mut r_cal = make_phys_renderer(ctx, view.cells, view.reg, base_cfg, tuning);
        let warm = FrameScene {
            world: Some(view.world),
            camera: view.camera,
            meshes: view.meshes,
            dynamic_lights: view.dyn_lights,
            sky: view.sky,
            fog_density: 0.0,
            post: manual_exposure(9.0),
            reset_history: true,
            ..FrameScene::default()
        };
        r_cal.warm_up_lighting(&ctx.device, &ctx.queue, &warm, 32);
        calibrate_ev(ctx, &mut r_cal, view.world, view.camera, view.sky, view.meshes, view.dyn_lights)
    };

    let run = |mode: Denoise| -> (Vec<f64>, Vec<f64>, Vec<GBufferSample>, usize) {
        let cfg = RenderConfig { denoise: mode, ..base_cfg };
        let mut r = make_phys_renderer(ctx, view.cells, view.reg, cfg, tuning);
        let warm = FrameScene {
            world: Some(view.world),
            camera: view.camera,
            meshes: view.meshes,
            dynamic_lights: view.dyn_lights,
            sky: view.sky,
            fog_density: 0.0,
            post: manual_exposure(ev),
            reset_history: true,
            ..FrameScene::default()
        };
        r.warm_up_lighting(&ctx.device, &ctx.queue, &warm, 48);

        let n_px = (W * H) as usize;
        let mut sum = vec![0.0f64; n_px];
        let mut sum2 = vec![0.0f64; n_px];
        let mut non_finite = 0usize;
        for f in 0..32u32 {
            let scene = FrameScene {
                world: Some(view.world),
                camera: view.camera,
                meshes: view.meshes,
                dynamic_lights: view.dyn_lights,
                sky: view.sky,
                fog_density: 0.0,
                post: manual_exposure(ev),
                reset_history: false,
                ..FrameScene::default()
            };
            let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
            let res = read_resolved_linear(ctx, &r);
            for (i, px) in res.iter().enumerate() {
                if !px[0].is_finite() || !px[1].is_finite() || !px[2].is_finite() {
                    non_finite += 1;
                    continue;
                }
                let l = f64::from(luma4(*px));
                sum[i] += l;
                sum2[i] += l * l;
            }
            if f == 31
                && mode == Denoise::Filtered
                && let Some(dn) = r.read_denoise_state(&ctx.device, &ctx.queue)
            {
                for v in [
                    &dn.history_diff,
                    &dn.moments,
                    &dn.history_spec,
                    &dn.filtered_diff,
                    &dn.filtered_spec,
                ]
                .into_iter()
                .flatten()
                {
                    non_finite += v.iter().filter(|p| p.iter().any(|c| !c.is_finite())).count();
                }
            }
        }
        let gb = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");
        (sum, sum2, gb.samples, non_finite)
    };

    let (f_sum, f_sum2, gb, non_finite) = run(Denoise::Filtered);
    let (r_sum, r_sum2, _, _) = run(Denoise::Raw);

    let nf = 32.0f64;
    let mut flt_cvs = Vec::new();
    let mut raw_cvs = Vec::new();
    for i in 0..(W * H) as usize {
        if !is_lit(&gb[i]) {
            continue;
        }
        let fm = f_sum[i] / nf;
        let rm = r_sum[i] / nf;
        if rm <= 1.0e-4 || fm <= 1.0e-5 {
            continue;
        }
        let f_sd = (f_sum2[i] / nf - fm * fm).max(0.0).sqrt();
        let r_sd = (r_sum2[i] / nf - rm * rm).max(0.0).sqrt();
        flt_cvs.push((f_sd / fm) as f32);
        raw_cvs.push((r_sd / rm) as f32);
    }
    flt_cvs.sort_by(f32::total_cmp);
    raw_cvs.sort_by(f32::total_cmp);

    StabilityMetrics {
        median_cv: percentile(&flt_cvs, 0.50),
        p95_cv: percentile(&flt_cvs, 0.95),
        raw_median_cv: percentile(&raw_cvs, 0.50),
        lit_pixels: flt_cvs.len(),
        non_finite,
    }
}

#[derive(Clone, Copy, Debug)]
struct MovingMetrics {
    median_rel: f32,
    p95_rel: f32,
    samples: usize,
}

fn eval_moving_camera(ctx: &GpuContext, sc: &InteriorScene, tuning: DenoiseTuning) -> MovingMetrics {
    let cfg = RenderConfig {
        shading: ShadingModel::Physical,
        quality: RayQuality::High,
        denoise: Denoise::Filtered,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (W, H),
        ..RenderConfig::default()
    };
    let mut r = make_phys_renderer(ctx, &sc.cells, &sc.reg, cfg, tuning);
    r.set_denoise_capture(true);

    let warm0 = FrameScene {
        world: Some(&sc.world),
        camera: sc.cam_static,
        meshes: Some(&sc.mesh_frame),
        dynamic_lights: &sc.dyn_lights,
        sky: sc.sky,
        fog_density: 0.0,
        post: manual_exposure(9.0),
        reset_history: true,
        ..FrameScene::default()
    };
    r.warm_up_lighting(&ctx.device, &ctx.queue, &warm0, 32);
    let ev = calibrate_ev(ctx, &mut r, &sc.world, sc.cam_static, sc.sky, Some(&sc.mesh_frame), &sc.dyn_lights);

    let warm_cal = FrameScene {
        world: Some(&sc.world),
        camera: sc.cam_static,
        meshes: Some(&sc.mesh_frame),
        dynamic_lights: &sc.dyn_lights,
        sky: sc.sky,
        fog_density: 0.0,
        post: manual_exposure(ev),
        reset_history: true,
        ..FrameScene::default()
    };
    r.warm_up_lighting(&ctx.device, &ctx.queue, &warm_cal, 48);

    let mut cam = sc.cam_static;
    let (_, right, _) = cam.basis();
    let mut prev_lum: Vec<f32> = read_resolved_linear(ctx, &r).into_iter().map(luma4).collect();
    let mut rels = Vec::new();

    for step in 0..24u32 {
        // Smooth lateral + subtle yaw tracking sweep inside the start cell.
        cam.pos[0] += right[0] * 0.010;
        cam.pos[1] += right[1] * 0.010;
        cam.yaw -= 0.004;
        let scene = FrameScene {
            world: Some(&sc.world),
            camera: cam,
            meshes: Some(&sc.mesh_frame),
            dynamic_lights: &sc.dyn_lights,
            sky: sc.sky,
            fog_density: 0.0,
            post: manual_exposure(ev),
            reset_history: false,
            ..FrameScene::default()
        };
        let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
        let cur_lum: Vec<f32> = read_resolved_linear(ctx, &r).into_iter().map(luma4).collect();
        if step >= 8 {
            let gb = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");
            let dn = r.read_denoise_state(&ctx.device, &ctx.queue).expect("denoise state");
            let reproj = dn.reprojection.as_ref().expect("reprojection");
            for i in 0..(W * H) as usize {
                if !is_lit(&gb.samples[i]) || reproj[i][2] < 0.99 {
                    continue;
                }
                let prev_l = sample_bilinear(&prev_lum, W as usize, H as usize, reproj[i][0], reproj[i][1]);
                let cur_l = cur_lum[i];
                let denom = cur_l.max(prev_l);
                if denom > 1.0e-4 {
                    rels.push((cur_l - prev_l).abs() / denom);
                }
            }
        }
        prev_lum = cur_lum;
    }

    rels.sort_by(f32::total_cmp);
    MovingMetrics { median_rel: percentile(&rels, 0.50), p95_rel: percentile(&rels, 0.95), samples: rels.len() }
}

#[derive(Clone, Copy, Debug)]
struct AccuracyMetrics {
    mare: f64,
    contact_ratio_flt: f64,
    contact_ratio_raw: f64,
    contact_rel_err: f64,
}

fn eval_accuracy_and_contact(
    ctx: &GpuContext,
    view: SceneView<'_>,
    contact: Option<(u32, [f32; 2])>,
    tuning: DenoiseTuning,
) -> AccuracyMetrics {
    let base_cfg = RenderConfig {
        shading: ShadingModel::Physical,
        quality: RayQuality::High,
        denoise: Denoise::Filtered,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (W, H),
        ..RenderConfig::default()
    };

    let ev = {
        let mut r_cal = make_phys_renderer(ctx, view.cells, view.reg, base_cfg, tuning);
        let warm = FrameScene {
            world: Some(view.world),
            camera: view.camera,
            meshes: view.meshes,
            dynamic_lights: view.dyn_lights,
            sky: view.sky,
            fog_density: 0.0,
            post: manual_exposure(9.0),
            reset_history: true,
            ..FrameScene::default()
        };
        r_cal.warm_up_lighting(&ctx.device, &ctx.queue, &warm, 32);
        calibrate_ev(ctx, &mut r_cal, view.world, view.camera, view.sky, view.meshes, view.dyn_lights)
    };

    let n_px = (W * H) as usize;

    // 1. Filtered frame after 48 warm-up frames.
    let mut r_flt = make_phys_renderer(ctx, view.cells, view.reg, base_cfg, tuning);
    let warm = FrameScene {
        world: Some(view.world),
        camera: view.camera,
        meshes: view.meshes,
        dynamic_lights: view.dyn_lights,
        sky: view.sky,
        fog_density: 0.0,
        post: manual_exposure(ev),
        reset_history: true,
        ..FrameScene::default()
    };
    r_flt.warm_up_lighting(&ctx.device, &ctx.queue, &warm, 48);
    // Freeze probes after warm-up so both Filtered and Raw reference compare against the identical probe field.
    r_flt.set_probe_updates(false);
    for _ in 0..32u32 {
        let scene = FrameScene {
            world: Some(view.world),
            camera: view.camera,
            meshes: view.meshes,
            dynamic_lights: view.dyn_lights,
            sky: view.sky,
            fog_density: 0.0,
            post: manual_exposure(ev),
            reset_history: false,
            ..FrameScene::default()
        };
        let _ = r_flt.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
    }
    let flt_rgb: Vec<[f32; 3]> = read_resolved_linear(ctx, &r_flt).into_iter().map(|p| [p[0], p[1], p[2]]).collect();
    let gb = r_flt.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");

    // 2. 128-frame Raw mean on the exact same renderer with identical converged probes.
    r_flt.config.denoise = Denoise::Raw;
    let raw_frames = 128u32;
    let mut raw_sum = vec![[0.0f64; 3]; n_px];
    for f in 0..raw_frames {
        let scene = FrameScene {
            world: Some(view.world),
            camera: view.camera,
            meshes: view.meshes,
            dynamic_lights: view.dyn_lights,
            sky: view.sky,
            fog_density: 0.0,
            post: manual_exposure(ev),
            reset_history: f == 0,
            ..FrameScene::default()
        };
        let _ = r_flt.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
        let lin = read_resolved_linear(ctx, &r_flt);
        for (dst, src) in raw_sum.iter_mut().zip(&lin) {
            dst[0] += f64::from(src[0]);
            dst[1] += f64::from(src[1]);
            dst[2] += f64::from(src[2]);
        }
    }
    let inv_n = 1.0 / f64::from(raw_frames);
    let raw_rgb: Vec<[f32; 3]> =
        raw_sum.into_iter().map(|s| [(s[0] * inv_n) as f32, (s[1] * inv_n) as f32, (s[2] * inv_n) as f32]).collect();

    let valid: Vec<bool> = gb
        .samples
        .iter()
        .enumerate()
        .map(|(i, s)| {
            is_lit(s)
                && flt_rgb[i].iter().all(|c| c.is_finite())
                && raw_rgb[i].iter().all(|c| c.is_finite())
                && luma3(raw_rgb[i]) > 1.0e-5
        })
        .collect();

    let cmp =
        CompareInput { width: W, height: H, test: &flt_rgb, reference: &raw_rgb, ref_variance: None, valid: &valid };
    let mare = mare_box3(&cmp);

    let (contact_ratio_flt, contact_ratio_raw, contact_rel_err) = if let Some((cell, xy)) = contact {
        let (mut c_flt, mut o_flt, mut c_raw, mut o_raw) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let (mut cn, mut on) = (0usize, 0usize);
        for (i, s) in gb.samples.iter().enumerate() {
            if s.surf != GBufferSample::SURF_FLOOR || s.cell != cell {
                continue;
            }
            let d_inf = (s.pos[0] - xy[0]).abs().max((s.pos[1] - xy[1]).abs());
            let lf = f64::from(luma3(flt_rgb[i]));
            let lr = f64::from(luma3(raw_rgb[i]));
            if d_inf <= 0.10 {
                c_flt += lf;
                c_raw += lr;
                cn += 1;
            } else if (0.22..=0.38).contains(&d_inf)
                && (0.12..=0.88).contains(&s.pos[0])
                && (0.12..=0.88).contains(&s.pos[1])
            {
                o_flt += lf;
                o_raw += lr;
                on += 1;
            }
        }
        if cn >= 20 && on >= 60 {
            let rf = (c_flt / cn as f64) / (o_flt / on as f64).max(1.0e-12);
            let rr = (c_raw / cn as f64) / (o_raw / on as f64).max(1.0e-12);
            let err = (rf / rr.max(1.0e-12) - 1.0).abs();
            (rf, rr, err)
        } else {
            (f64::NAN, f64::NAN, f64::NAN)
        }
    } else {
        (f64::NAN, f64::NAN, f64::NAN)
    };

    AccuracyMetrics { mare, contact_ratio_flt, contact_ratio_raw, contact_rel_err }
}

#[derive(Clone, Copy, Debug)]
struct HfMetrics {
    hf_ratio_sun: f64,
    hf_ratio_local: f64,
    mare_sun: f64,
    mare_local: f64,
}

fn eval_brick_hf_detail(ctx: &GpuContext, sc: &BrickDetailScene, tuning: DenoiseTuning) -> HfMetrics {
    let measure = |sky: SkySettings, lights: &[DynamicLightInput]| -> (f64, f64) {
        let base_cfg = RenderConfig {
            shading: ShadingModel::Physical,
            quality: RayQuality::High,
            denoise: Denoise::Filtered,
            upscale_mode: UpscaleMode::Bilinear,
            output_size: (W, H),
            ..RenderConfig::default()
        };
        let mut r = make_phys_renderer(ctx, &sc.cells, &sc.reg, base_cfg, tuning);
        let warm0 = FrameScene {
            world: Some(&sc.world),
            camera: sc.camera,
            dynamic_lights: lights,
            sky,
            fog_density: 0.0,
            post: manual_exposure(9.0),
            reset_history: true,
            ..FrameScene::default()
        };
        r.warm_up_lighting(&ctx.device, &ctx.queue, &warm0, 32);
        let ev = calibrate_ev(ctx, &mut r, &sc.world, sc.camera, sky, None, lights);

        let warm_cal = FrameScene {
            world: Some(&sc.world),
            camera: sc.camera,
            dynamic_lights: lights,
            sky,
            fog_density: 0.0,
            post: manual_exposure(ev),
            reset_history: true,
            ..FrameScene::default()
        };
        r.warm_up_lighting(&ctx.device, &ctx.queue, &warm_cal, 32);
        r.set_probe_updates(false);

        for _ in 0..32u32 {
            let scene = FrameScene {
                world: Some(&sc.world),
                camera: sc.camera,
                dynamic_lights: lights,
                sky,
                fog_density: 0.0,
                post: manual_exposure(ev),
                reset_history: false,
                ..FrameScene::default()
            };
            let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
        }
        let flt_rgb: Vec<[f32; 3]> = read_resolved_linear(ctx, &r).into_iter().map(|p| [p[0], p[1], p[2]]).collect();
        let gb = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");

        // 128-frame Raw mean + per-pixel variance of the mean for noise-corrected hf_energy.
        r.config.denoise = Denoise::Raw;
        let n_px = (W * H) as usize;
        let raw_frames = 128u32;
        let nf = f64::from(raw_frames);
        let mut raw_sum = vec![[0.0f64; 3]; n_px];
        let mut l_sum = vec![0.0f64; n_px];
        let mut l_sum2 = vec![0.0f64; n_px];
        for f in 0..raw_frames {
            let scene = FrameScene {
                world: Some(&sc.world),
                camera: sc.camera,
                dynamic_lights: lights,
                sky,
                fog_density: 0.0,
                post: manual_exposure(ev),
                reset_history: f == 0,
                ..FrameScene::default()
            };
            let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
            let lin = read_resolved_linear(ctx, &r);
            for i in 0..n_px {
                let p = lin[i];
                raw_sum[i][0] += f64::from(p[0]);
                raw_sum[i][1] += f64::from(p[1]);
                raw_sum[i][2] += f64::from(p[2]);
                let l = f64::from(luma4(p));
                l_sum[i] += l;
                l_sum2[i] += l * l;
            }
        }
        let mut raw_rgb = Vec::with_capacity(n_px);
        let mut ref_var_mean = Vec::with_capacity(n_px);
        for i in 0..n_px {
            raw_rgb.push([
                (raw_sum[i][0] / nf) as f32,
                (raw_sum[i][1] / nf) as f32,
                (raw_sum[i][2] / nf) as f32,
            ]);
            let lm = l_sum[i] / nf;
            let sample_var = (l_sum2[i] / nf - lm * lm).max(0.0);
            ref_var_mean.push((sample_var / nf) as f32);
        }
        let valid: Vec<bool> = gb
            .samples
            .iter()
            .enumerate()
            .map(|(i, s)| s.surf == GBufferSample::SURF_WALL && luma3(raw_rgb[i]) > 1.0e-5)
            .collect();
        let cmp = CompareInput {
            width: W,
            height: H,
            test: &flt_rgb,
            reference: &raw_rgb,
            ref_variance: Some(&ref_var_mean),
            valid: &valid,
        };
        let (_, _, ratio) = hf_energy(&cmp);
        let mare = mare_box3(&cmp);
        (ratio, mare)
    };

    let (hf_ratio_sun, mare_sun) = measure(sc.sky_sun, &[]);
    let (hf_ratio_local, mare_local) = measure(sc.sky_dark, &sc.dyn_lights);
    HfMetrics { hf_ratio_sun, hf_ratio_local, mare_sun, mare_local }
}

/// Wang et al. (2004) 11x11 Gaussian SSIM (sigma = 1.5, C1 = 0.01^2, C2 = 0.03^2) on [0, 1] display luminance.
fn ssim_display_luma(a: &[f64], b: &[f64], w: usize, h: usize) -> f64 {
    let mut g = [[0.0f64; 11]; 11];
    let mut g_sum = 0.0f64;
    let inv_2s2 = 1.0 / (2.0 * 1.5 * 1.5);
    for (wy, row) in g.iter_mut().enumerate() {
        let dy = wy as f64 - 5.0;
        for (wx, slot) in row.iter_mut().enumerate() {
            let dx = wx as f64 - 5.0;
            let v = (-(dx * dx + dy * dy) * inv_2s2).exp();
            *slot = v;
            g_sum += v;
        }
    }
    for row in &mut g {
        for slot in row.iter_mut() {
            *slot /= g_sum;
        }
    }
    const C1: f64 = 0.01 * 0.01;
    const C2: f64 = 0.03 * 0.03;

    let mut ssim_sum = 0.0f64;
    let mut windows = 0usize;
    for cy in 5..(h - 5) {
        for cx in 5..(w - 5) {
            let (mut mu_a, mut mu_b, mut s_aa, mut s_bb, mut s_ab) = (0.0, 0.0, 0.0, 0.0, 0.0);
            for (dy, grow) in g.iter().enumerate() {
                let row = (cy - 5 + dy) * w;
                for (dx, &wt) in grow.iter().enumerate() {
                    let idx = row + (cx - 5 + dx);
                    let va = a[idx];
                    let vb = b[idx];
                    mu_a += wt * va;
                    mu_b += wt * vb;
                    s_aa += wt * va * va;
                    s_bb += wt * vb * vb;
                    s_ab += wt * va * vb;
                }
            }
            let var_a = (s_aa - mu_a * mu_a).max(0.0);
            let var_b = (s_bb - mu_b * mu_b).max(0.0);
            let cov = s_ab - mu_a * mu_b;
            let num = (2.0 * mu_a * mu_b + C1) * (2.0 * cov + C2);
            let den = (mu_a * mu_a + mu_b * mu_b + C1) * (var_a + var_b + C2);
            ssim_sum += num / den;
            windows += 1;
        }
    }
    ssim_sum / windows.max(1) as f64
}

fn rgba8_display_luma(rgba: &[u8]) -> Vec<f64> {
    rgba.as_chunks::<4>()
        .0
        .iter()
        .map(|p| {
            let r = f64::from(p[0]) / 255.0;
            let g = f64::from(p[1]) / 255.0;
            let b = f64::from(p[2]) / 255.0;
            0.2126 * r + 0.7152 * g + 0.0722 * b
        })
        .collect()
}

#[derive(Clone, Copy, Debug)]
struct UpscaleMetrics {
    ssim: f64,
    max_overshoot: f64,
    p99_overshoot: f64,
    edge_pixels: usize,
}

fn eval_upscale_reconstruction(
    ctx: &GpuContext,
    sc: &UpscaleCourtyardScene,
    tuning: DenoiseTuning,
    rcas_sharpness_override: Option<f32>,
) -> UpscaleMetrics {
    const OW: u32 = 384;
    const OH: u32 = 216;

    let mut base_cfg = RenderConfig {
        shading: ShadingModel::Physical,
        quality: RayQuality::High,
        denoise: Denoise::Filtered,
        upscale_mode: UpscaleMode::TsrRcas,
        quality_preset: QualityPreset::NativeAA,
        output_size: (OW, OH),
        ..RenderConfig::default()
    };
    if let Some(sh) = rcas_sharpness_override {
        base_cfg.rcas_sharpness = sh;
    }

    let no_bloom_post = |ev100: f32| {
        let mut p = manual_exposure(ev100);
        p.bloom_intensity = 0.0;
        p
    };

    // Calibrate EV100 once so NativeAA and Performance share identical manual exposure.
    let ev = {
        let mut r_cal = make_phys_renderer(ctx, &sc.cells, &sc.reg, base_cfg, tuning);
        let warm = FrameScene {
            world: Some(&sc.world),
            camera: sc.camera,
            meshes: Some(&sc.mesh_frame),
            sky: sc.sky,
            fog_density: 0.0,
            post: no_bloom_post(12.0),
            reset_history: true,
            ..FrameScene::default()
        };
        r_cal.warm_up_lighting(&ctx.device, &ctx.queue, &warm, 24);
        calibrate_ev(ctx, &mut r_cal, &sc.world, sc.camera, sc.sky, Some(&sc.mesh_frame), &[])
    };

    let render_preset = |preset: QualityPreset| -> (Vec<u8>, manifold_render::GBufferReadback) {
        let cfg = RenderConfig { quality_preset: preset, ..base_cfg };
        let mut r = make_phys_renderer(ctx, &sc.cells, &sc.reg, cfg, tuning);
        let warm = FrameScene {
            world: Some(&sc.world),
            camera: sc.camera,
            meshes: Some(&sc.mesh_frame),
            sky: sc.sky,
            fog_density: 0.0,
            post: no_bloom_post(ev),
            reset_history: true,
            ..FrameScene::default()
        };
        r.warm_up_lighting(&ctx.device, &ctx.queue, &warm, 32);
        let mut out = Vec::new();
        for f in 0..64u32 {
            let scene = FrameScene {
                world: Some(&sc.world),
                camera: sc.camera,
                meshes: Some(&sc.mesh_frame),
                sky: sc.sky,
                fog_density: 0.0,
                post: no_bloom_post(ev),
                reset_history: f == 0,
                ..FrameScene::default()
            };
            out = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene).0;
        }
        let gb = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");
        (out, gb)
    };

    let (nat_rgba, nat_gb) = render_preset(QualityPreset::NativeAA);
    let (perf_rgba, _) = render_preset(QualityPreset::Performance);

    let nat_y = rgba8_display_luma(&nat_rgba);
    let perf_y = rgba8_display_luma(&perf_rgba);
    let ssim = ssim_display_luma(&perf_y, &nat_y, OW as usize, OH as usize);

    // Measure sky silhouette overshoot along all pixels within 2 px of a sky <-> solid boundary.
    let wi = OW as i32;
    let hi = OH as i32;
    let is_sky = |x: i32, y: i32| -> bool {
        let s = nat_gb.at(x as u32, y as u32).surf;
        s == GBufferSample::SURF_MISS || s == 1 || s == 12
    };
    let mut overshoots = Vec::new();
    for y in 2..(hi - 2) {
        for x in 2..(wi - 2) {
            let mut has_sky = false;
            let mut has_solid = false;
            let mut nmin = f64::INFINITY;
            let mut nmax = f64::NEG_INFINITY;
            for dy in -2..=2 {
                for dx in -2..=2 {
                    let nx = x + dx;
                    let ny = y + dy;
                    if is_sky(nx, ny) {
                        has_sky = true;
                    } else {
                        has_solid = true;
                    }
                    let v = nat_y[(ny * wi + nx) as usize];
                    nmin = nmin.min(v);
                    nmax = nmax.max(v);
                }
            }
            let step = nmax - nmin;
            if has_sky && has_solid && step >= 0.12 {
                let p = perf_y[(y * wi + x) as usize];
                let over = (p - nmax).max(0.0).max((nmin - p).max(0.0)) / step;
                overshoots.push(over as f32);
            }
        }
    }
    overshoots.sort_by(f32::total_cmp);
    let max_overshoot = overshoots.last().copied().unwrap_or(0.0) as f64;
    let p99_overshoot = percentile(&overshoots, 0.99) as f64;

    UpscaleMetrics { ssim, max_overshoot, p99_overshoot, edge_pixels: overshoots.len() }
}

fn measure_denoise_pass_ms(ctx: &GpuContext, view: SceneView<'_>, tuning: DenoiseTuning) -> (f64, f64) {
    if !ctx.device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
        return (f64::NAN, f64::NAN);
    }
    let cfg = RenderConfig {
        shading: ShadingModel::Physical,
        quality: RayQuality::High,
        denoise: Denoise::Filtered,
        upscale_mode: UpscaleMode::TsrRcas,
        quality_preset: QualityPreset::Performance,
        output_size: (2560, 1440), // 1280x720 traced
        ..RenderConfig::default()
    };
    let mut r = make_phys_renderer(ctx, view.cells, view.reg, cfg, tuning);
    r.set_gpu_timing(true);
    let post = manual_exposure(10.0);
    let mut samples = Vec::with_capacity(64);
    for f in 0..96u32 {
        let scene = FrameScene {
            world: Some(view.world),
            camera: view.camera,
            meshes: view.meshes,
            dynamic_lights: view.dyn_lights,
            sky: view.sky,
            fog_density: 0.0,
            post,
            reset_history: f == 0,
            ..FrameScene::default()
        };
        let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
        if f >= 32
            && let Some(pt) = r.gpu_pass_ms()
            && let Some(&(_, ms)) = pt.passes.iter().find(|(id, _)| *id == PassId::Denoise)
        {
            samples.push(ms);
        }
    }
    samples.sort_by(f64::total_cmp);
    if samples.is_empty() {
        return (f64::NAN, f64::NAN);
    }
    let med = samples[samples.len() / 2];
    let p90 = samples[((samples.len() - 1) as f64 * 0.90).round() as usize];
    (med, p90)
}

#[test]
fn check3a_static_temporal_stability_interior_and_foliage() {
    let Some(ctx) = physical_context_or_skip("r79 check3a_static_temporal_stability") else { return };
    let tuning = DenoiseTuning::default();

    let interior = build_interior_scene();
    let m_int = eval_static_stability(&ctx, interior.view(interior.cam_static), tuning);
    eprintln!(
        "R79 Check 3a Interior: lit={} median_cv={:.4} ({:.2}%), p95_cv={:.4} ({:.2}%), raw_med={:.4}, non_finite={}",
        m_int.lit_pixels,
        m_int.median_cv,
        m_int.median_cv * 100.0,
        m_int.p95_cv,
        m_int.p95_cv * 100.0,
        m_int.raw_median_cv,
        m_int.non_finite,
    );
    assert_eq!(m_int.non_finite, 0, "interior produced non-finite denoiser/resolved values");
    assert!(m_int.lit_pixels > 5000, "too few lit interior pixels: {}", m_int.lit_pixels);
    assert!(m_int.median_cv <= 0.03, "interior static median CV {:.4} > 0.03", m_int.median_cv);
    assert!(m_int.p95_cv <= 0.10, "interior static p95 CV {:.4} > 0.10", m_int.p95_cv);

    let foliage = build_foliage_scene();
    let m_fol = eval_static_stability(&ctx, foliage.view(), tuning);
    eprintln!(
        "R79 Check 3a Foliage:  lit={} median_cv={:.4} ({:.2}%), p95_cv={:.4} ({:.2}%), raw_med={:.4}, non_finite={}",
        m_fol.lit_pixels,
        m_fol.median_cv,
        m_fol.median_cv * 100.0,
        m_fol.p95_cv,
        m_fol.p95_cv * 100.0,
        m_fol.raw_median_cv,
        m_fol.non_finite,
    );
    assert_eq!(m_fol.non_finite, 0, "foliage produced non-finite denoiser/resolved values");
    assert!(m_fol.lit_pixels > 3000, "too few lit foliage pixels: {}", m_fol.lit_pixels);
    assert!(m_fol.median_cv <= 0.03, "foliage static median CV {:.4} > 0.03", m_fol.median_cv);
    assert!(m_fol.p95_cv <= 0.10, "foliage static p95 CV {:.4} > 0.10", m_fol.p95_cv);
}

#[test]
fn check3b_moving_camera_stability() {
    let Some(ctx) = physical_context_or_skip("r79 check3b_moving_camera_stability") else { return };
    let interior = build_interior_scene();
    let m = eval_moving_camera(&ctx, &interior, DenoiseTuning::default());
    eprintln!(
        "R79 Check 3b Moving: samples={} median_rel={:.4} ({:.2}%), p95_rel={:.4} ({:.2}%)",
        m.samples,
        m.median_rel,
        m.median_rel * 100.0,
        m.p95_rel,
        m.p95_rel * 100.0,
    );
    assert!(m.samples > 10_000, "too few reprojected moving samples: {}", m.samples);
    assert!(m.median_rel <= 0.04, "moving-camera median relative change {:.4} > 0.04", m.median_rel);
}

#[test]
fn check4_accuracy_and_contact_shadow_preservation() {
    let Some(ctx) = physical_context_or_skip("r79 check4_accuracy_and_contact_shadow_preservation") else { return };
    let tuning = DenoiseTuning::default();

    let interior = build_interior_scene();
    let m_int = eval_accuracy_and_contact(&ctx, interior.view(interior.cam_static), None, tuning);
    let m_contact = eval_accuracy_and_contact(
        &ctx,
        interior.view(interior.cam_contact),
        Some((interior.contact_cell, interior.contact_xy)),
        tuning,
    );
    eprintln!(
        "R79 Check 4 Interior: mare={:.4} ({:.2}%), contact_mare={:.4}, contact_ratio flt={:.4} vs raw={:.4} (rel_err={:.2}%)",
        m_int.mare,
        m_int.mare * 100.0,
        m_contact.mare,
        m_contact.contact_ratio_flt,
        m_contact.contact_ratio_raw,
        m_contact.contact_rel_err * 100.0,
    );
    assert!(m_int.mare <= 0.10, "interior 3x3-box MARE {:.4} > 0.10", m_int.mare);
    assert!(m_contact.contact_ratio_raw < 0.85, "contact box raw shadow too weak: {:.4}", m_contact.contact_ratio_raw);
    assert!(
        m_contact.contact_rel_err <= 0.15,
        "contact shadow ratio error {:.4} > 0.15 (flt={:.4} vs raw={:.4})",
        m_contact.contact_rel_err,
        m_contact.contact_ratio_flt,
        m_contact.contact_ratio_raw,
    );

    let foliage = build_foliage_scene();
    let m_fol = eval_accuracy_and_contact(&ctx, foliage.view(), None, tuning);
    eprintln!("R79 Check 4 Foliage:  mare={:.4} ({:.2}%)", m_fol.mare, m_fol.mare * 100.0);
    assert!(m_fol.mare <= 0.15, "foliage 3x3-box MARE {:.4} > 0.15", m_fol.mare);
}

#[test]
fn check8a_high_frequency_normal_map_detail() {
    let Some(ctx) = physical_context_or_skip("r79 check8a_high_frequency_normal_map_detail") else { return };
    let brick = build_brick_detail_scene();
    let m = eval_brick_hf_detail(&ctx, &brick, DenoiseTuning::default());
    eprintln!(
        "R79 Check 8a Brick HF: sun_hf={:.4} (mare={:.4}), local_hf={:.4} (mare={:.4})",
        m.hf_ratio_sun, m.mare_sun, m.hf_ratio_local, m.mare_local,
    );
    assert!(m.hf_ratio_sun >= 0.85, "grazing-sun brick HF retention {:.4} < 0.85", m.hf_ratio_sun);
    assert!(m.hf_ratio_local >= 0.85, "grazing-local brick HF retention {:.4} < 0.85", m.hf_ratio_local);
}

#[test]
fn check8b_upscaler_reconstruction_and_sky_silhouette() {
    let Some(ctx) = physical_context_or_skip("r79 check8b_upscaler_reconstruction") else { return };
    let yard = build_upscale_courtyard_scene();
    let m = eval_upscale_reconstruction(&ctx, &yard, DenoiseTuning::default(), None);
    eprintln!(
        "R79 Check 8b Upscale: ssim={:.4}, max_overshoot={:.4} ({:.2}%), p99_overshoot={:.4} ({:.2}%), edge_px={}",
        m.ssim,
        m.max_overshoot,
        m.max_overshoot * 100.0,
        m.p99_overshoot,
        m.p99_overshoot * 100.0,
        m.edge_pixels,
    );
    assert!(m.edge_pixels >= 200, "too few sky-silhouette edge pixels: {}", m.edge_pixels);
    assert!(m.ssim >= 0.90, "Performance vs NativeAA luminance SSIM {:.4} < 0.90", m.ssim);
    assert!(m.max_overshoot <= 0.05, "sky silhouette max overshoot {:.4} > 0.05", m.max_overshoot);
}

/// Comprehensive parameter sweep and 720p denoise pass timing benchmark (run explicitly with `--ignored --nocapture`).
#[test]
#[ignore = "parameter sweep & GPU timing table for R79 tuning"]
fn r79_parameter_sweep() {
    let Some(ctx) = physical_context_or_skip("r79_parameter_sweep") else { return };
    let interior = build_interior_scene();
    let foliage = build_foliage_scene();
    let brick = build_brick_detail_scene();
    let yard = build_upscale_courtyard_scene();

    let tuned = DenoiseTuning::default();
    let pre_r79 = DenoiseTuning {
        moments_alpha_min: 0.2,
        spec_antilag_k: 3.0,
        filter_iterations: 3,
        sigma_luminance: 4.0,
        sigma_visibility: 4.0,
        ..tuned
    };
    let candidates: Vec<(&str, DenoiseTuning)> = vec![
        ("pre_r79_params", pre_r79),
        ("tuned_default", tuned),
        ("tuned_iter=3", DenoiseTuning { filter_iterations: 3, ..tuned }),
        ("tuned_iter=1", DenoiseTuning { filter_iterations: 1, ..tuned }),
        ("diff_len=48", DenoiseTuning { diff_max_len: 48.0, ..tuned }),
        ("sigma_l=2.5", DenoiseTuning { sigma_luminance: 2.5, ..tuned }),
        ("sigma_l=4.0", DenoiseTuning { sigma_luminance: 4.0, ..tuned }),
        ("sigma_v=2.0", DenoiseTuning { sigma_visibility: 2.0, ..tuned }),
        ("sigma_v=4.0", DenoiseTuning { sigma_visibility: 4.0, ..tuned }),
        ("n_pow=96_sn=192", DenoiseTuning { normal_power: 96.0, shading_normal_power: 192.0, ..tuned }),
        ("plane=0.5", DenoiseTuning { plane_sigma_px: 0.5, ..tuned }),
        ("sal=6.0", DenoiseTuning { spec_antilag_k: 6.0, ..tuned }),
        ("mom_a=0.12", DenoiseTuning { moments_alpha_min: 0.12, ..tuned }),
        ("short_h=8.0", DenoiseTuning { short_history_len: 8.0, ..tuned }),
    ];

    eprintln!(
        "{:<20} | {:>7} {:>7} | {:>7} {:>7} | {:>7} | {:>7} {:>7} {:>7} | {:>7} {:>7} | {:>7} {:>7} | {:>6} {:>6}",
        "variant",
        "int_med",
        "int_p95",
        "fol_med",
        "fol_p95",
        "mov_med",
        "int_mar",
        "fol_mar",
        "cnt_err",
        "hf_sun",
        "hf_loc",
        "ssim",
        "ovr_max",
        "dn_int",
        "dn_fol"
    );
    for (name, t) in candidates {
        let s_int = eval_static_stability(&ctx, interior.view(interior.cam_static), t);
        let s_fol = eval_static_stability(&ctx, foliage.view(), t);
        let mov = eval_moving_camera(&ctx, &interior, t);
        let acc_int = eval_accuracy_and_contact(&ctx, interior.view(interior.cam_static), None, t);
        let acc_cnt = eval_accuracy_and_contact(
            &ctx,
            interior.view(interior.cam_contact),
            Some((interior.contact_cell, interior.contact_xy)),
            t,
        );
        let acc_fol = eval_accuracy_and_contact(&ctx, foliage.view(), None, t);
        let hf = eval_brick_hf_detail(&ctx, &brick, t);
        let up = eval_upscale_reconstruction(&ctx, &yard, t, None);
        let (dn_int_ms, _) = measure_denoise_pass_ms(&ctx, interior.view(interior.cam_static), t);
        let (dn_fol_ms, _) = measure_denoise_pass_ms(&ctx, foliage.view(), t);
        eprintln!(
            "{:<20} | {:>6.2}% {:>6.2}% | {:>6.2}% {:>6.2}% | {:>6.2}% | {:>6.2}% {:>6.2}% {:>6.2}% | {:>7.4} {:>7.4} | {:>7.4} {:>6.2}% | {:>5.2}ms {:>5.2}ms",
            name,
            s_int.median_cv * 100.0,
            s_int.p95_cv * 100.0,
            s_fol.median_cv * 100.0,
            s_fol.p95_cv * 100.0,
            mov.median_rel * 100.0,
            acc_int.mare * 100.0,
            acc_fol.mare * 100.0,
            acc_cnt.contact_rel_err * 100.0,
            hf.hf_ratio_sun,
            hf.hf_ratio_local,
            up.ssim,
            up.max_overshoot * 100.0,
            dn_int_ms,
            dn_fol_ms,
        );
    }

    eprintln!("\n--- Check 8b RCAS Sharpness Sweep (physical exact clamp) ---");
    for sh in [0.0f32, 0.10, 0.15, 0.25, 0.35, 0.45] {
        let up = eval_upscale_reconstruction(&ctx, &yard, tuned, Some(sh));
        eprintln!(
            "rcas_sharpness={sh:.2}: ssim={:.4}, max_overshoot={:.2}%, p99_overshoot={:.2}%",
            up.ssim,
            up.max_overshoot * 100.0,
            up.p99_overshoot * 100.0,
        );
    }
}
