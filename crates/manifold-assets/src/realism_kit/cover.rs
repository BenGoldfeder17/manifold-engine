//! Procedural ground-cover clumps (`kit_grass_NN` and `kit_pebbles_NN`).

use super::geom::{MeshBuilder, bounds};
use super::gltf_writer::{KitImage, KitMaterial, KitMesh, KitNode, KitScene, write_glb};
use super::manifest::{KitImportHints, KitMeshEntry, round_1e6};
use super::noise::fbm3;
use super::rock::displaced_icosphere;
use super::{KitGroup, KitOptions, KitProfile, KitSink, group_rng};
use crate::math::{cross3, linear_to_srgb, normalize3};
use manifold_core::Rng;
use std::collections::BTreeMap;
use std::f32::consts::TAU;

/// Number of grass clumps and pebble clumps per profile (`8` Full, `2` Quick).
pub(crate) fn cover_variant_count(profile: KitProfile) -> u32 {
    match profile {
        KitProfile::Full => 8,
        KitProfile::Quick => 2,
    }
}

/// Build one grass clump scene (`64` blades Full / `16` Quick, double-sided with 16×64 gradient).
pub fn grass_clump(profile: KitProfile, index: u32, seed: u32) -> Result<KitScene, String> {
    let (blades, segs) = match profile {
        KitProfile::Full => (64u32, 4u32),
        KitProfile::Quick => (16u32, 2u32),
    };
    let mut rng = Rng::new(u64::from(seed));
    let mut mb = MeshBuilder::new();

    for _ in 0..blades {
        let r_root = 0.15 * rng.f32().sqrt();
        let a_root = rng.f32() * TAU;
        let rx = r_root * a_root.cos();
        let ry = r_root * a_root.sin();

        let h = 0.18 + 0.17 * rng.f32();
        let base_w = 0.006 + 0.003 * rng.f32();
        let az = rng.f32() * TAU;
        let bend = (20.0 + 30.0 * rng.f32()).to_radians();
        let (saz, caz) = az.sin_cos();
        let bend_dir = [caz, saz, 0.0];
        let side_dir = [-saz, caz, 0.0];
        let horiz_tip = 0.5 * h * bend.sin();
        let z_drop = 0.12 * h * bend.sin();

        let blade_base = mb.positions.len() as u32;
        for k in 0..segs {
            let t = k as f32 / segs as f32;
            let hw = 0.5 * base_w * (1.0 - t);
            let cx = rx + bend_dir[0] * horiz_tip * t * t;
            let cy = ry + bend_dir[1] * horiz_tip * t * t;
            let cz = -0.01 + h * t - z_drop * t * t;

            // Derivative of blade centreline for smooth outward normal perpendicular to blade width.
            let tang = normalize3([
                bend_dir[0] * 2.0 * horiz_tip * t,
                bend_dir[1] * 2.0 * horiz_tip * t,
                h - 2.0 * z_drop * t,
            ]);
            let nor = normalize3(cross3(side_dir, tang));
            let v_uv = 1.0 - t;

            mb.positions.push([cx - side_dir[0] * hw, cy - side_dir[1] * hw, cz]);
            mb.normals.push(nor);
            mb.uvs.push([0.0, v_uv]);

            mb.positions.push([cx + side_dir[0] * hw, cy + side_dir[1] * hw, cz]);
            mb.normals.push(nor);
            mb.uvs.push([1.0, v_uv]);
        }

        // Tip vertex (t = 1, v = 0).
        let tip_idx = mb.positions.len() as u32;
        let tip_tang = normalize3([bend_dir[0] * 2.0 * horiz_tip, bend_dir[1] * 2.0 * horiz_tip, h - 2.0 * z_drop]);
        let tip_nor = normalize3(cross3(side_dir, tip_tang));
        mb.positions.push([rx + bend_dir[0] * horiz_tip, ry + bend_dir[1] * horiz_tip, -0.01 + h - z_drop]);
        mb.normals.push(tip_nor);
        mb.uvs.push([0.5, 0.0]);

        for k in 0..(segs - 1) {
            let l0 = blade_base + k * 2;
            let r0 = l0 + 1;
            let l1 = l0 + 2;
            let r1 = l0 + 3;
            mb.indices.extend_from_slice(&[l0, r0, r1, l0, r1, l1]);
        }
        let last_l = blade_base + (segs - 1) * 2;
        mb.indices.extend_from_slice(&[last_l, last_l + 1, tip_idx]);
    }

    // 16 x 64 linear gradient texture (v = 0 tip, v = 1 root), stored sRGB.
    let tip_col = if index.is_multiple_of(2) { [0.22_f32, 0.30, 0.08] } else { [0.30, 0.26, 0.12] };
    let root_col = [0.04_f32, 0.07, 0.02];
    let mut grad = vec![255u8; 16 * 64 * 4];
    for y in 0..64usize {
        let t = (y as f32 + 0.5) / 64.0; // 0 at tip (top), 1 at root (bottom)
        let r = (linear_to_srgb(tip_col[0] + (root_col[0] - tip_col[0]) * t) * 255.0).round() as u8;
        let g = (linear_to_srgb(tip_col[1] + (root_col[1] - tip_col[1]) * t) * 255.0).round() as u8;
        let b = (linear_to_srgb(tip_col[2] + (root_col[2] - tip_col[2]) * t) * 255.0).round() as u8;
        for x in 0..16usize {
            let o = (y * 16 + x) * 4;
            grad[o] = r;
            grad[o + 1] = g;
            grad[o + 2] = b;
            grad[o + 3] = 255;
        }
    }

    let name = format!("kit_grass_{index:02}");
    let prim = mb.finish(0);

    let mut mat = KitMaterial::new("grass");
    mat.base_color_texture = Some(0);
    mat.double_sided = true;
    mat.roughness_factor = 0.6;
    mat.metallic_factor = 0.0;

    let mut scene = KitScene::new(&name);
    scene.images.push(KitImage { name: format!("{name}_grad"), width: 16, height: 64, rgba: grad });
    scene.materials.push(mat);
    scene.meshes.push(KitMesh { name: name.clone(), primitives: vec![prim] });
    let mut node = KitNode::new(&name);
    node.mesh = Some(0);
    scene.nodes.push(node);
    scene.roots.push(0);
    Ok(scene)
}

const PEBBLE_CLUMP_PALETTE: [[f32; 3]; 6] = [
    [0.34, 0.33, 0.31],
    [0.42, 0.39, 0.34],
    [0.28, 0.27, 0.27],
    [0.46, 0.42, 0.36],
    [0.31, 0.28, 0.25],
    [0.24, 0.25, 0.27],
];

/// Build one opaque pebble clump scene (5–12 displaced icospheres of subdivision 3 in a 0.2 m disc).
pub fn pebble_clump(_profile: KitProfile, index: u32, seed: u32) -> Result<KitScene, String> {
    let mut rng = Rng::new(u64::from(seed));
    let count = 5 + rng.below(8);
    let mut mb = MeshBuilder::new();
    let squash = [1.0_f32, 0.8, 0.55];

    for _ in 0..count {
        let pr = 0.2 * rng.f32().sqrt();
        let pa = rng.f32() * TAU;
        let px = pr * pa.cos();
        let py = pr * pa.sin();
        let yaw = rng.f32() * TAU;
        let (sy, cy) = yaw.sin_cos();

        let radius = 0.015 + 0.035 * rng.f32();
        let p_seed = rng.next_u32();
        let pebble = displaced_icosphere(
            3,
            |d| {
                let x = d[0] / squash[0];
                let y = d[1] / squash[1];
                let z = d[2] / squash[2];
                let re = 1.0 / (x * x + y * y + z * z).sqrt().max(1.0e-12);
                let disp = 0.12 * fbm3(d, 2.0, 0, 3, 0.5, p_seed);
                let r = radius * re * (1.0 + disp);
                [d[0] * r, d[1] * r, d[2] * r]
            },
            0.25 * (1.107_149 / 3.0),
        );

        let mut z_min = f32::INFINITY;
        let mut z_max = f32::NEG_INFINITY;
        for p in &pebble.positions {
            z_min = z_min.min(p[2]);
            z_max = z_max.max(p[2]);
        }
        let z_shift = -z_min - 0.30 * (z_max - z_min);

        let base = mb.positions.len() as u32;
        for (pos, nor) in pebble.positions.iter().zip(&pebble.normals) {
            mb.positions.push([px + cy * pos[0] - sy * pos[1], py + sy * pos[0] + cy * pos[1], pos[2] + z_shift]);
            mb.normals.push(normalize3([cy * nor[0] - sy * nor[1], sy * nor[0] + cy * nor[1], nor[2]]));
        }
        mb.uvs.extend_from_slice(&pebble.uvs);
        for &ix in &pebble.indices {
            mb.indices.push(base + ix);
        }
    }

    let name = format!("kit_pebbles_{index:02}");
    let prim = mb.finish(0);
    let col = PEBBLE_CLUMP_PALETTE[rng.below(PEBBLE_CLUMP_PALETTE.len())];
    let mut mat = KitMaterial::new("pebbles");
    mat.base_color_factor = [col[0], col[1], col[2], 1.0];
    mat.roughness_factor = 0.65;
    mat.metallic_factor = 0.0;

    let mut scene = KitScene::new(&name);
    scene.materials.push(mat);
    scene.meshes.push(KitMesh { name: name.clone(), primitives: vec![prim] });
    let mut node = KitNode::new(&name);
    node.mesh = Some(0);
    scene.nodes.push(node);
    scene.roots.push(0);
    Ok(scene)
}

/// Generate the `cover` kit group (grass clumps followed by pebble clumps).
pub(crate) fn generate_cover(opts: &KitOptions, sink: &mut dyn KitSink) -> Result<Vec<KitMeshEntry>, String> {
    let count = cover_variant_count(opts.profile);
    let mut rng = group_rng(opts.seed, KitGroup::Cover);
    let mut entries = Vec::with_capacity((count * 2) as usize);

    for idx in 0..count {
        let seed = rng.next_u32();
        let scene = grass_clump(opts.profile, idx, seed)?;
        let path = format!("meshes/{}.glb", scene.name);
        let bytes = write_glb(&scene)?;
        sink.put(&path, &bytes)?;
        let (lo, hi) = bounds(&scene.meshes[0].primitives);
        entries.push(KitMeshEntry {
            name: scene.name.clone(),
            group: KitGroup::Cover.name().to_string(),
            file: path,
            triangles: scene.triangle_count(),
            vertices: scene.vertex_count(),
            primitives: 1,
            materials: 1,
            bounds_min_m: [round_1e6(lo[0]), round_1e6(lo[1]), round_1e6(lo[2])],
            bounds_max_m: [round_1e6(hi[0]), round_1e6(hi[1]), round_1e6(hi[2])],
            origin: "base centre at the ground".to_string(),
            import: KitImportHints { real_scale: true, keep_origin: true, texture_size: 256 },
            maps: vec!["base_color".to_string()],
            tangents: true,
            tags: vec!["ground_cover".to_string(), "foliage".to_string()],
            facts: BTreeMap::new(),
            clips: Vec::new(),
            notes: "double-sided opaque grass blades with root-to-tip colour gradient".to_string(),
        });
    }

    for idx in 0..count {
        let seed = rng.next_u32();
        let scene = pebble_clump(opts.profile, idx, seed)?;
        let path = format!("meshes/{}.glb", scene.name);
        let bytes = write_glb(&scene)?;
        sink.put(&path, &bytes)?;
        let (lo, hi) = bounds(&scene.meshes[0].primitives);
        entries.push(KitMeshEntry {
            name: scene.name.clone(),
            group: KitGroup::Cover.name().to_string(),
            file: path,
            triangles: scene.triangle_count(),
            vertices: scene.vertex_count(),
            primitives: 1,
            materials: 1,
            bounds_min_m: [round_1e6(lo[0]), round_1e6(lo[1]), round_1e6(lo[2])],
            bounds_max_m: [round_1e6(hi[0]), round_1e6(hi[1]), round_1e6(hi[2])],
            origin: "base centre at the ground".to_string(),
            import: KitImportHints { real_scale: true, keep_origin: true, texture_size: 256 },
            maps: Vec::new(),
            tangents: true,
            tags: vec!["ground_cover".to_string()],
            facts: BTreeMap::new(),
            clips: Vec::new(),
            notes: "opaque displaced icosphere pebbles sunk 30% below z = 0".to_string(),
        });
    }

    Ok(entries)
}
