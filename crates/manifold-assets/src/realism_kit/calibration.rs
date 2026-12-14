//! The `calibration` asset group of the realism kit (deterministic, seed-independent).

use super::geom::{MeshBuilder, bounds};
use super::gltf_writer::{KitImage, KitMaterial, KitMesh, KitNode, KitScene, KitVolume, write_glb};
use super::manifest::{KitFileEntry, KitImportHints, KitMeshEntry, round_1e6};
use super::maps::{encode_png_rgba8, height_to_normal_map, luminance_rec709};
use super::{KitGroup, KitOptions, KitProfile, KitSink};
use crate::math::{dot3, normalize3};
use std::collections::BTreeMap;

/// 24-patch ColorChecker Classic sRGB reference values (6 columns x 4 rows, top row first).
pub const CHART_SRGB: [[u8; 3]; 24] = [
    [115, 82, 68],
    [194, 150, 130],
    [98, 122, 157],
    [87, 108, 67],
    [133, 128, 177],
    [103, 189, 170],
    [214, 126, 44],
    [80, 91, 166],
    [193, 90, 99],
    [94, 60, 108],
    [157, 188, 64],
    [224, 163, 46],
    [56, 61, 150],
    [70, 148, 73],
    [175, 54, 60],
    [231, 199, 31],
    [187, 86, 149],
    [8, 133, 161],
    [243, 243, 242],
    [200, 200, 200],
    [160, 160, 160],
    [122, 122, 121],
    [85, 85, 85],
    [52, 52, 52],
];

/// Patch names matching [`CHART_SRGB`].
pub const CHART_NAMES: [&str; 24] = [
    "dark skin",
    "light skin",
    "blue sky",
    "foliage",
    "blue flower",
    "bluish green",
    "orange",
    "purplish blue",
    "moderate red",
    "purple",
    "yellow green",
    "orange yellow",
    "blue",
    "green",
    "red",
    "yellow",
    "magenta",
    "cyan",
    "white",
    "neutral 8",
    "neutral 6.5",
    "neutral 5",
    "neutral 3.5",
    "black",
];

fn make_single_mesh_scene(name: &str, mesh: KitMesh, materials: Vec<KitMaterial>, images: Vec<KitImage>) -> KitScene {
    let mut scene = KitScene::new(name);
    let mut root = KitNode::new(name);
    root.mesh = Some(0);
    scene.nodes.push(root);
    scene.roots.push(0);
    scene.meshes.push(mesh);
    scene.materials = materials;
    scene.images = images;
    scene
}

fn build_chart_image(profile: KitProfile) -> KitImage {
    let cell: u32 = match profile {
        KitProfile::Full => 256,
        KitProfile::Quick => 32,
    };
    let border = cell / 16;
    let width = cell * 6;
    let height = cell * 4;
    let mut rgba = vec![0u8; (width * height * 4) as usize];
    for row in 0..4 {
        for col in 0..6 {
            let patch = CHART_SRGB[(row * 6 + col) as usize];
            for y in 0..cell {
                let in_y = y >= border && y < cell - border;
                for x in 0..cell {
                    let in_x = x >= border && x < cell - border;
                    let rgb = if in_x && in_y { patch } else { [20, 20, 20] };
                    let px = col * cell + x;
                    let py = row * cell + y;
                    let o = ((py * width + px) * 4) as usize;
                    rgba[o] = rgb[0];
                    rgba[o + 1] = rgb[1];
                    rgba[o + 2] = rgb[2];
                    rgba[o + 3] = 255;
                }
            }
        }
    }
    KitImage { name: "chart".to_string(), width, height, rgba }
}

/// Height field (metres) for the 1 x 1 m orientation tiles: nine spherical domes + a raised `+u` arrow.
fn tile_height_field(side: u32) -> Vec<f32> {
    let n = side as usize;
    let mut h = vec![0.0f32; n * n];
    const DOME_CENTRES: [f32; 3] = [0.25, 0.50, 0.75];
    const FOOTPRINT_R: f32 = 0.12;
    const SPHERE_R: f32 = 0.255;
    let base_z = (SPHERE_R * SPHERE_R - FOOTPRINT_R * FOOTPRINT_R).sqrt();

    let slope_len = (0.10_f32.hypot(0.035)).max(1.0e-6);

    for r in 0..n {
        let v = (r as f32 + 0.5) / side as f32;
        for c in 0..n {
            let u = (c as f32 + 0.5) / side as f32;
            let mut val = 0.0f32;

            // (a) Nine spherical caps.
            for &cv in &DOME_CENTRES {
                for &cu in &DOME_CENTRES {
                    let dr = (u - cu).hypot(v - cv);
                    if dr < FOOTPRINT_R {
                        let dome = (SPHERE_R * SPHERE_R - dr * dr).sqrt() - base_z;
                        val = val.max(dome);
                    }
                }
            }

            // (b) Raised arrow pointing to +u in v in [0.03, 0.11].
            // Extend the bar slightly past u = 0.60 into the triangular head (still strictly inside
            // the head's half-height) so the bar/head join has no inner crease.
            let d_bar = (u - 0.35).min(0.62 - u).min(v - 0.055).min(0.085 - v);
            let d_head_base = u - 0.60;
            let d_head_top = (-(u - 0.60) * 0.035 + (v - 0.035) * 0.10) / slope_len;
            let d_head_bot = (-(u - 0.60) * 0.035 - (v - 0.105) * 0.10) / slope_len;
            let d_head = d_head_base.min(d_head_top).min(d_head_bot);
            let d_in = d_bar.max(d_head);
            if d_in > 0.0 {
                let arrow_h = 0.006 * (d_in / 0.008).clamp(0.0, 1.0);
                val = val.max(arrow_h);
            }

            h[r * n + c] = val;
        }
    }
    h
}

fn build_tile_normal_image(profile: KitProfile) -> KitImage {
    let side: u32 = match profile {
        KitProfile::Full => 1024,
        KitProfile::Quick => 128,
    };
    let h = tile_height_field(side);
    let rgba = height_to_normal_map(&h, side, side, 1.0 / side as f32, false);
    KitImage { name: "tile_normal".to_string(), width: side, height: side, rgba }
}

fn shade_normal_reference(normal_img: &KitImage, light_ts: [f32; 3]) -> Vec<u8> {
    let l = normalize3(light_ts);
    let n_px = (normal_img.width * normal_img.height) as usize;
    let mut rgba = vec![0u8; n_px * 4];
    for i in 0..n_px {
        let o = i * 4;
        let n = normalize3([
            normal_img.rgba[o] as f32 / 255.0 * 2.0 - 1.0,
            normal_img.rgba[o + 1] as f32 / 255.0 * 2.0 - 1.0,
            normal_img.rgba[o + 2] as f32 / 255.0 * 2.0 - 1.0,
        ]);
        let g = (dot3(n, l).clamp(0.0, 1.0) * 255.0).round() as u8;
        rgba[o] = g;
        rgba[o + 1] = g;
        rgba[o + 2] = g;
        rgba[o + 3] = 255;
    }
    rgba
}

/// Build the 7 x 7 sphere + 24-patch colour chart calibration board scene.
pub fn build_calibration_board(profile: KitProfile) -> KitScene {
    let mut materials = Vec::with_capacity(51);
    let mut plate_mat = KitMaterial::new("board_plate");
    plate_mat.base_color_factor = [0.05, 0.05, 0.05, 1.0];
    plate_mat.metallic_factor = 0.0;
    plate_mat.roughness_factor = 0.7;
    materials.push(plate_mat);

    for r in 0..7 {
        for c in 0..7 {
            let mut m = KitMaterial::new(&format!("sphere_r{r}_c{c}"));
            m.base_color_factor = [0.5, 0.5, 0.5, 1.0];
            m.metallic_factor = r as f32 / 6.0;
            m.roughness_factor = c as f32 / 6.0;
            materials.push(m);
        }
    }

    let mut chart_mat = KitMaterial::new("color_chart");
    chart_mat.base_color_factor = [1.0, 1.0, 1.0, 1.0];
    chart_mat.metallic_factor = 0.0;
    chart_mat.roughness_factor = 0.85;
    chart_mat.base_color_texture = Some(0);
    materials.push(chart_mat);

    let mut primitives = Vec::with_capacity(51);
    let mut plate = MeshBuilder::new();
    plate.add_box([-0.02, -0.90, 0.0], [0.02, 0.90, 1.30], 1.0);
    primitives.push(plate.finish(0));

    for r in 0..7 {
        for c in 0..7 {
            let mut sp = MeshBuilder::new();
            let centre = [0.09, -0.81 + 0.15 * c as f32, 1.17 - 0.15 * r as f32];
            sp.add_uv_sphere(centre, 0.06, 32, 16);
            primitives.push(sp.finish(1 + r * 7 + c));
        }
    }

    let mut chart = MeshBuilder::new();
    chart.add_quad([0.021, 0.25, 0.95], [0.0, 0.60, 0.0], [0.0, 0.0, -0.40], [0.0, 0.0], [1.0, 1.0]);
    primitives.push(chart.finish(50));

    make_single_mesh_scene(
        "kit_calibration_board",
        KitMesh { name: "kit_calibration_board".to_string(), primitives },
        materials,
        vec![build_chart_image(profile)],
    )
}

/// Build the chrome sphere scene.
pub fn build_chrome_sphere() -> KitScene {
    let mut m = KitMaterial::new("chrome");
    m.base_color_factor = [0.549, 0.556, 0.554, 1.0];
    m.metallic_factor = 1.0;
    m.roughness_factor = 0.02;

    let mut mb = MeshBuilder::new();
    mb.add_uv_sphere([0.0, 0.0, 0.25], 0.25, 64, 32);

    make_single_mesh_scene(
        "kit_chrome_sphere",
        KitMesh { name: "kit_chrome_sphere".to_string(), primitives: vec![mb.finish(0)] },
        vec![m],
        Vec::new(),
    )
}

/// Build the framed thin-glass pane scene (`KHR_materials_transmission` + `KHR_materials_ior`).
pub fn build_glass_pane() -> KitScene {
    let mut pane_mat = KitMaterial::new("glass_thin");
    pane_mat.base_color_factor = [1.0, 1.0, 1.0, 1.0];
    pane_mat.metallic_factor = 0.0;
    pane_mat.roughness_factor = 0.0;
    pane_mat.transmission = Some(1.0);
    pane_mat.ior = Some(1.5);
    pane_mat.double_sided = true;

    let mut frame_mat = KitMaterial::new("pane_frame");
    frame_mat.base_color_factor = [0.8, 0.8, 0.8, 1.0];
    frame_mat.metallic_factor = 0.0;
    frame_mat.roughness_factor = 0.5;

    let mut pane = MeshBuilder::new();
    pane.add_quad([0.0, -0.60, 1.45], [0.0, 1.20, 0.0], [0.0, 0.0, -1.40], [0.0, 0.0], [1.0, 1.0]);

    let mut frame = MeshBuilder::new();
    frame.add_box([-0.03, -0.65, 0.0], [0.03, 0.65, 0.05], 1.0);
    frame.add_box([-0.03, -0.65, 1.45], [0.03, 0.65, 1.50], 1.0);
    frame.add_box([-0.03, -0.65, 0.05], [0.03, -0.60, 1.45], 1.0);
    frame.add_box([-0.03, 0.60, 0.05], [0.03, 0.65, 1.45], 1.0);

    make_single_mesh_scene(
        "kit_glass_pane",
        KitMesh { name: "kit_glass_pane".to_string(), primitives: vec![pane.finish(0), frame.finish(1)] },
        vec![pane_mat, frame_mat],
        Vec::new(),
    )
}

/// Build the solid-glass bottle scene (`KHR_materials_volume`).
pub fn build_glass_bottle() -> KitScene {
    const PROFILE: [(f32, f32); 14] = [
        (0.0, 0.0),
        (0.034, 0.0),
        (0.038, 0.002),
        (0.040, 0.008),
        (0.040, 0.180),
        (0.037, 0.205),
        (0.026, 0.230),
        (0.016, 0.245),
        (0.013, 0.255),
        (0.013, 0.285),
        (0.015, 0.288),
        (0.015, 0.298),
        (0.013, 0.300),
        (0.0, 0.300),
    ];

    let mut m = KitMaterial::new("glass_solid");
    m.base_color_factor = [1.0, 1.0, 1.0, 1.0];
    m.metallic_factor = 0.0;
    m.roughness_factor = 0.02;
    m.transmission = Some(1.0);
    m.ior = Some(1.5);
    m.volume = Some(KitVolume { thickness: 0.08, attenuation_distance: 0.15, attenuation_color: [0.75, 0.90, 0.78] });

    let mut mb = MeshBuilder::new();
    mb.add_lathe([0.0, 0.0, 0.0], &PROFILE, 48);

    make_single_mesh_scene(
        "kit_glass_bottle",
        KitMesh { name: "kit_glass_bottle".to_string(), primitives: vec![mb.finish(0)] },
        vec![m],
        Vec::new(),
    )
}

/// Build the 2,000 cd/m2 emissive ceiling fixture (origin = top centre mounting point).
pub fn build_emissive_fixture() -> (KitScene, f32) {
    let mut housing_mat = KitMaterial::new("fixture_housing");
    housing_mat.base_color_factor = [0.85, 0.85, 0.85, 1.0];
    housing_mat.metallic_factor = 0.0;
    housing_mat.roughness_factor = 0.45;

    let factor = [1.0, 0.94, 0.86];
    let strength = 2000.0 / luminance_rec709(factor);
    let mut diff_mat = KitMaterial::new("fixture_diffuser");
    diff_mat.base_color_factor = [0.9, 0.9, 0.9, 1.0];
    diff_mat.metallic_factor = 0.0;
    diff_mat.roughness_factor = 0.3;
    diff_mat.emissive_factor = factor;
    diff_mat.emissive_strength = strength;

    let mut housing = MeshBuilder::new();
    housing.add_box([-0.31, -0.31, -0.06], [0.31, 0.31, 0.0], 1.0);

    let mut diffuser = MeshBuilder::new();
    diffuser.add_quad_with_normal(
        [-0.29, -0.29, -0.061],
        [0.58, 0.0, 0.0],
        [0.0, 0.58, 0.0],
        [0.0, 0.0],
        [1.0, 1.0],
        [0.0, 0.0, -1.0],
    );

    let scene = make_single_mesh_scene(
        "kit_emissive_fixture",
        KitMesh { name: "kit_emissive_fixture".to_string(), primitives: vec![housing.finish(0), diffuser.finish(1)] },
        vec![housing_mat, diff_mat],
        Vec::new(),
    );
    (scene, strength)
}

/// Build the floor normal-map orientation tile (plain left, UV-mirrored right).
pub fn build_orientation_tile_floor(normal_img: KitImage) -> KitScene {
    let mut m = KitMaterial::new("tile_surface");
    m.base_color_factor = [0.5, 0.5, 0.5, 1.0];
    m.metallic_factor = 0.0;
    m.roughness_factor = 0.6;
    m.normal_texture = Some(0);

    let mut plain = MeshBuilder::new();
    plain.add_quad_with_normal(
        [-1.0, 0.5, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0],
        [1.0, 1.0],
        [0.0, 0.0, 1.0],
    );
    let mut mirrored = MeshBuilder::new();
    mirrored.add_quad_with_normal(
        [1.0, 0.5, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0],
        [1.0, 1.0],
        [0.0, 0.0, 1.0],
    );

    make_single_mesh_scene(
        "kit_orientation_tile_floor",
        KitMesh {
            name: "kit_orientation_tile_floor".to_string(),
            primitives: vec![plain.finish(0), mirrored.finish(0)],
        },
        vec![m],
        vec![normal_img],
    )
}

/// Build the wall normal-map orientation tile (plain left, UV-mirrored right, facing `+x`).
pub fn build_orientation_tile_wall(normal_img: KitImage) -> KitScene {
    let mut m = KitMaterial::new("tile_surface");
    m.base_color_factor = [0.5, 0.5, 0.5, 1.0];
    m.metallic_factor = 0.0;
    m.roughness_factor = 0.6;
    m.normal_texture = Some(0);

    let mut plain = MeshBuilder::new();
    plain.add_quad_with_normal(
        [0.0, -1.0, 1.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, 0.0],
        [1.0, 1.0],
        [1.0, 0.0, 0.0],
    );
    let mut mirrored = MeshBuilder::new();
    mirrored.add_quad_with_normal(
        [0.0, 1.0, 1.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, 0.0],
        [1.0, 1.0],
        [1.0, 0.0, 0.0],
    );

    make_single_mesh_scene(
        "kit_orientation_tile_wall",
        KitMesh {
            name: "kit_orientation_tile_wall".to_string(),
            primitives: vec![plain.finish(0), mirrored.finish(0)],
        },
        vec![m],
        vec![normal_img],
    )
}

/// Build the 0.30 m contact-shadow calibration box.
pub fn build_contact_box() -> KitScene {
    let mut m = KitMaterial::new("contact_matte");
    m.base_color_factor = [0.35, 0.35, 0.35, 1.0];
    m.metallic_factor = 0.0;
    m.roughness_factor = 0.8;

    let mut mb = MeshBuilder::new();
    mb.add_box([-0.15, -0.15, 0.0], [0.15, 0.15, 0.30], 1.0);

    make_single_mesh_scene(
        "kit_contact_box",
        KitMesh { name: "kit_contact_box".to_string(), primitives: vec![mb.finish(0)] },
        vec![m],
        Vec::new(),
    )
}

/// Build the overlapping mesh wall panel occluder (1 cell wide x 1.5 cells tall + 2 cm overlap).
pub fn build_mesh_wall_panel() -> KitScene {
    let mut m = KitMaterial::new("wall_panel");
    m.base_color_factor = [0.7, 0.7, 0.7, 1.0];
    m.metallic_factor = 0.0;
    m.roughness_factor = 0.9;

    let mut mb = MeshBuilder::new();
    mb.add_box([-0.06, -1.02, -0.02], [0.06, 1.02, 3.02], 1.0);

    make_single_mesh_scene(
        "kit_mesh_wall_panel",
        KitMesh { name: "kit_mesh_wall_panel".to_string(), primitives: vec![mb.finish(0)] },
        vec![m],
        Vec::new(),
    )
}

struct EntrySpec<'a> {
    origin: &'a str,
    tags: &'a [&'a str],
    facts: BTreeMap<String, f64>,
    notes: &'a str,
}

fn emit_scene(scene: &KitScene, spec: EntrySpec<'_>, sink: &mut dyn KitSink) -> Result<KitMeshEntry, String> {
    let file = format!("meshes/{}.glb", scene.name);
    let glb = write_glb(scene)?;
    sink.put(&file, &glb)?;

    let prims: Vec<_> = scene.meshes.iter().flat_map(|m| m.primitives.iter()).cloned().collect();
    let (bmin, bmax) = bounds(&prims);
    let largest_side = scene.images.iter().map(|i| i.width.max(i.height)).max().unwrap_or(256);

    let mut maps = Vec::new();
    if scene.materials.iter().any(|m| m.base_color_texture.is_some()) {
        maps.push("base_color".to_string());
    }
    if scene.materials.iter().any(|m| m.normal_texture.is_some()) {
        maps.push("normal".to_string());
    }
    if scene.materials.iter().any(|m| m.orm_texture.is_some()) {
        maps.push("orm".to_string());
    }
    if scene.materials.iter().any(|m| m.emissive_texture.is_some()) {
        maps.push("emissive".to_string());
    }
    let tangents = prims.iter().all(|p| p.tangents.is_some());

    Ok(KitMeshEntry {
        name: scene.name.clone(),
        group: KitGroup::Calibration.name().to_string(),
        file,
        triangles: scene.triangle_count(),
        vertices: scene.vertex_count(),
        primitives: prims.len() as u32,
        materials: scene.materials.len() as u32,
        bounds_min_m: [round_1e6(bmin[0]), round_1e6(bmin[1]), round_1e6(bmin[2])],
        bounds_max_m: [round_1e6(bmax[0]), round_1e6(bmax[1]), round_1e6(bmax[2])],
        origin: spec.origin.to_string(),
        import: KitImportHints { real_scale: true, keep_origin: true, texture_size: largest_side },
        maps,
        tangents,
        tags: spec.tags.iter().map(|s| (*s).to_string()).collect(),
        facts: spec.facts,
        clips: Vec::new(),
        notes: spec.notes.to_string(),
    })
}

/// Generate all calibration meshes and orientation reference PNGs into `sink`.
pub fn generate_calibration(
    opts: &KitOptions,
    sink: &mut dyn KitSink,
) -> Result<(Vec<KitMeshEntry>, Vec<KitFileEntry>), String> {
    let mut meshes = Vec::with_capacity(9);

    // 1. Calibration board.
    let board = build_calibration_board(opts.profile);
    let mut board_facts = BTreeMap::new();
    board_facts.insert("chart_patch_pitch_m".to_string(), 0.10);
    board_facts.insert("sphere_diameter_m".to_string(), 0.12);
    board_facts.insert("sphere_pitch_m".to_string(), 0.15);
    meshes.push(emit_scene(
        &board,
        EntrySpec {
            origin: "base centre",
            tags: &["calibration", "chart"],
            facts: board_facts,
            notes: "7x7 metallic/roughness spheres plus 24-patch ColorChecker Classic chart.",
        },
        sink,
    )?);

    // 2. Chrome sphere.
    let chrome = build_chrome_sphere();
    meshes.push(emit_scene(
        &chrome,
        EntrySpec {
            origin: "base",
            tags: &["chrome"],
            facts: BTreeMap::new(),
            notes: "Reference mirror-like chrome sphere (metallic 1, roughness 0.02).",
        },
        sink,
    )?);

    // 3. Thin glass pane.
    let pane = build_glass_pane();
    let mut pane_facts = BTreeMap::new();
    pane_facts.insert("ior".to_string(), 1.5);
    pane_facts.insert("transmission".to_string(), 1.0);
    meshes.push(emit_scene(
        &pane,
        EntrySpec {
            origin: "base centre",
            tags: &["glass_thin"],
            facts: pane_facts,
            notes: "Double-sided thin-walled glass pane in a matte frame (no volume).",
        },
        sink,
    )?);

    // 4. Solid glass bottle.
    let bottle = build_glass_bottle();
    let mut bottle_facts = BTreeMap::new();
    bottle_facts.insert("attenuation_distance_m".to_string(), 0.15);
    bottle_facts.insert("ior".to_string(), 1.5);
    bottle_facts.insert("thickness_m".to_string(), 0.08);
    meshes.push(emit_scene(
        &bottle,
        EntrySpec {
            origin: "base centre",
            tags: &["glass_solid"],
            facts: bottle_facts,
            notes: "Solid (no cavity) on purpose: refraction handles at most two interfaces; a hollow bottle has four.",
        },
        sink,
    )?);

    // 5. Emissive ceiling fixture.
    let (fixture_scene, strength) = build_emissive_fixture();
    let area = 0.58_f64 * 0.58_f64;
    let lum = 2000.0_f64;
    let mut fix_facts = BTreeMap::new();
    fix_facts.insert("emissive_strength".to_string(), f64::from(strength));
    fix_facts.insert("emitter_area_m2".to_string(), area);
    fix_facts.insert("flux_lm".to_string(), std::f64::consts::PI * lum * area);
    fix_facts.insert("intensity_cd".to_string(), lum * area);
    fix_facts.insert("luminance_cd_m2".to_string(), lum);
    meshes.push(emit_scene(
        &fixture_scene,
        EntrySpec {
            origin: "top centre (mounting point)",
            tags: &["emitter"],
            facts: fix_facts,
            notes: "2,000 cd/m2 warm white ceiling diffuser.",
        },
        sink,
    )?);

    // 6 & 7. Floor and wall orientation tiles + lit reference PNGs.
    let tile_normal = build_tile_normal_image(opts.profile);
    let lit_left_rgba = shade_normal_reference(&tile_normal, [-1.0, 0.0, 1.0]);
    let lit_top_rgba = shade_normal_reference(&tile_normal, [0.0, 1.0, 1.0]);
    let lit_left_png = encode_png_rgba8(tile_normal.width, tile_normal.height, &lit_left_rgba)?;
    let lit_top_png = encode_png_rgba8(tile_normal.width, tile_normal.height, &lit_top_rgba)?;

    let floor_tile = build_orientation_tile_floor(tile_normal.clone());
    meshes.push(emit_scene(
        &floor_tile,
        EntrySpec {
            origin: "centre",
            tags: &["tangent_test"],
            facts: BTreeMap::new(),
            notes: "Plain (x in [-1, 0]) and UV-mirrored (x in [0, 1]) floor normal-map orientation tile.",
        },
        sink,
    )?);

    let wall_tile = build_orientation_tile_wall(tile_normal);
    meshes.push(emit_scene(
        &wall_tile,
        EntrySpec {
            origin: "base centre",
            tags: &["tangent_test"],
            facts: BTreeMap::new(),
            notes: "Plain (y in [-1, 0]) and UV-mirrored (y in [0, 1]) wall normal-map orientation tile facing +x.",
        },
        sink,
    )?);

    // 8. Contact box.
    let contact = build_contact_box();
    meshes.push(emit_scene(
        &contact,
        EntrySpec {
            origin: "base centre",
            tags: &["contact"],
            facts: BTreeMap::new(),
            notes: "0.30 m matte box for contact-shadow and grounding checks.",
        },
        sink,
    )?);

    // 9. Mesh wall panel.
    let wall_panel = build_mesh_wall_panel();
    meshes.push(emit_scene(
        &wall_panel,
        EntrySpec {
            origin: "centre of the panel's floor line",
            tags: &["occluder"],
            facts: BTreeMap::new(),
            notes: "1 cell wide by 1.5 cells tall with 2 cm overlap on every edge for light-leak tests.",
        },
        sink,
    )?);

    let left_path = "references/kit_orientation_tile_lit_left.png";
    let top_path = "references/kit_orientation_tile_lit_top.png";
    sink.put(left_path, &lit_left_png)?;
    sink.put(top_path, &lit_top_png)?;
    let references = vec![
        KitFileEntry {
            name: "kit_orientation_tile_lit_left".to_string(),
            file: left_path.to_string(),
            notes: "Normal map shaded with tangent-space light from image left: L = normalize(-1, 0, 1).".to_string(),
        },
        KitFileEntry {
            name: "kit_orientation_tile_lit_top".to_string(),
            file: top_path.to_string(),
            notes: "Normal map shaded with tangent-space light from image top: L = normalize(0, 1, 1).".to_string(),
        },
    ];

    Ok((meshes, references))
}
