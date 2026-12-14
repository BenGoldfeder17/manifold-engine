//! Shared procedural foliage scenes and meshes for the foliage lane tests (no stock content).

#![allow(dead_code)]

use manifold_assets::bvh::MeshGpuFrame;
use manifold_assets::mesh_texture::{LARGE_MESH_TEX_SIZE, MeshTexClass};
use manifold_assets::starter::MeshPlacement;
use manifold_assets::{AssetRegistry, CoordSpace, MESH_TEX_SIZE, MeshAsset, MeshNode, PartBuilder};
use manifold_core::builder::Patch;
use manifold_core::consts::mat;
use manifold_core::view::Camera;
use manifold_core::world::{LevelMeta, Pose, SkySettings, World};
use manifold_core::{Rng, WorldBuilder};

pub fn sun_sky() -> SkySettings {
    // 60-degree elevation sun toward +X, +Z.
    let el = 60.0_f32.to_radians();
    SkySettings {
        enabled: true,
        sun_dir: [el.cos(), 0.0, el.sin()],
        sun_color: [1.0, 0.96, 0.90],
        sun_intensity: 2.2,
        zenith_color: [0.32, 0.56, 0.92],
        horizon_color: [0.68, 0.78, 0.90],
        ..SkySettings::default()
    }
}

/// Open-boundary sky-lid Euclidean yard of `w x h` cells with ceiling at `lid`.
pub fn open_yard(w: u32, h: u32, lid: f32) -> (World, Patch) {
    let mut b = WorldBuilder::new();
    let patch = b.euclidean_room(w, h, 0.0, lid, mat::CONCRETE, mat::CONCRETE, mat::SKY, true, 0);
    b.open_boundary(&patch);
    let world =
        b.finish(LevelMeta { name: "foliage yard".into(), sky: sun_sky(), fog_density: 0.0, ..LevelMeta::default() });
    (world, patch)
}

/// Generate a deterministic leaf-sprig alpha-cutout RGBA8 layer of `size_px x size_px` (~40% opaque
/// coverage with soft alpha fringes, solid leaf interiors, and transparent outer corners).
pub fn leaf_blob_layer(size_px: u32, seed: u64) -> Vec<u8> {
    let mut rng = Rng::new(seed);
    let centers = [
        (0.50f32, 0.50f32, 0.22f32, 0.22f32),
        (0.62, 0.62, 0.20, 0.20),
        (0.38, 0.38, 0.20, 0.20),
        (0.56, 0.42, 0.16, 0.15),
        (0.44, 0.58, 0.16, 0.15),
        (0.68, 0.50, 0.14, 0.14),
        (0.32, 0.50, 0.14, 0.14),
    ];
    let mut leaves = Vec::with_capacity(centers.len());
    for &(cx, cy, rx, ry) in &centers {
        let jx = cx + (rng.f32() - 0.5) * 0.03;
        let jy = cy + (rng.f32() - 0.5) * 0.03;
        let g = (115.0 + rng.f32() * 65.0) as u8;
        let r_col = (42.0 + rng.f32() * 35.0) as u8;
        let b_col = (36.0 + rng.f32() * 28.0) as u8;
        leaves.push((jx, jy, rx, ry, [r_col, g, b_col]));
    }
    let side = size_px as usize;
    let inv = 1.0 / size_px as f32;
    let mut out = vec![0u8; side * side * 4];
    for y in 0..side {
        let fy = (y as f32 + 0.5) * inv;
        for x in 0..side {
            let fx = (x as f32 + 0.5) * inv;
            let mut best_a = 0.0_f32;
            let mut col = [48u8, 128, 42];
            for &(cx, cy, rx, ry, rgb) in &leaves {
                let dx = (fx - cx) / rx;
                let dy = (fy - cy) / ry;
                let d = (dx * dx + dy * dy).sqrt();
                if d < 1.04 {
                    let t = ((1.04 - d) / 0.10).clamp(0.0, 1.0);
                    if t > best_a {
                        best_a = t;
                        col = rgb;
                    }
                }
            }
            let o = (y * side + x) * 4;
            out[o] = col[0];
            out[o + 1] = col[1];
            out[o + 2] = col[2];
            out[o + 3] = (best_a * 255.0).round() as u8;
        }
    }
    out
}

fn single_root() -> Vec<MeshNode> {
    vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])]
}

/// Upright cut-out leaf card (`size_px` = 256 or 1024), 1 cell tall, facing `-X`.
pub fn cutout_card_mesh(id: &str, size_px: u32, cutoff: f32, seed: u64) -> MeshAsset {
    let is_large = size_px >= LARGE_MESH_TEX_SIZE;
    let side = if is_large { LARGE_MESH_TEX_SIZE } else { MESH_TEX_SIZE };
    let layer = leaf_blob_layer(side, seed);
    let tex_word = if is_large { MeshTexClass::Large.word(0) } else { 0 };

    let mut pb = PartBuilder::new(0);
    pb.set_texture(tex_word);
    pb.set_alpha_cutoff(cutoff);
    pb.add_quad_uv(
        [[0.0, 0.5, 0.0], [0.0, -0.5, 0.0], [0.0, -0.5, 1.0], [0.0, 0.5, 1.0]],
        [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
        [-1.0, 0.0, 0.0],
        [1.0; 4],
        0.75,
        0.0,
    );
    let (small, large) = if is_large { (Vec::new(), vec![layer]) } else { (vec![layer], Vec::new()) };
    let mut asset = MeshAsset::finish_full(
        id,
        "foliage",
        "cutout card",
        CoordSpace::ManifoldZUp,
        single_root(),
        vec![pb.finish()],
        Vec::new(),
        small,
        1.0,
    );
    if !large.is_empty() {
        asset = asset.with_large_textures(large);
    }
    asset
}

/// Crossed cut-out foliage cards around a woody trunk box, height 3.0 cells.
pub fn card_tree_mesh(id: &str, cards: usize, seed: u64) -> MeshAsset {
    let mut rng = Rng::new(seed);
    let layer = leaf_blob_layer(MESH_TEX_SIZE, seed ^ 0xA5A5_5A5A);

    let mut pb = PartBuilder::new(0);
    // Opaque trunk.
    pb.set_alpha_cutoff(0.0);
    pb.add_box([-0.10, -0.10, 0.0], [0.10, 0.10, 1.5], [0.36, 0.25, 0.16, 1.0], 0.9, 0.0);

    // Crossed cut-out leaf cards forming a 3-cell-tall crown (`z = 1.1..3.0`).
    pb.set_texture(0);
    pb.set_alpha_cutoff(0.5);
    let n_cards = cards.max(2);
    for i in 0..n_cards {
        let ang = (i as f32 / n_cards as f32) * std::f32::consts::PI + (rng.f32() - 0.5) * 0.18;
        let (sa, ca) = ang.sin_cos();
        let rad = 0.72 + rng.f32() * 0.25;
        let z0 = 1.10 + rng.f32() * 0.35;
        let z1 = (z0 + 1.45 + rng.f32() * 0.25).min(3.0);
        let ox = (rng.f32() - 0.5) * 0.20;
        let oy = (rng.f32() - 0.5) * 0.20;
        let p0 = [ox - ca * rad, oy - sa * rad, z0];
        let p1 = [ox + ca * rad, oy + sa * rad, z0];
        let p2 = [ox + ca * rad, oy + sa * rad, z1];
        let p3 = [ox - ca * rad, oy - sa * rad, z1];
        let n = [-sa, ca, 0.0];
        let lerp3 = |a: [f32; 3], b: [f32; 3], t: f32| {
            [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
        };
        let pt = |s: f32, t: f32| lerp3(lerp3(p0, p1, s), lerp3(p3, p2, s), t);
        for gy in 0..2 {
            let t0 = gy as f32 * 0.5;
            let t1 = (gy + 1) as f32 * 0.5;
            let v0 = 1.0 - t0;
            let v1 = 1.0 - t1;
            for gx in 0..2 {
                let s0 = gx as f32 * 0.5;
                let s1 = (gx + 1) as f32 * 0.5;
                pb.add_quad_uv(
                    [pt(s0, t0), pt(s1, t0), pt(s1, t1), pt(s0, t1)],
                    [[s0, v0], [s1, v0], [s1, v1], [s0, v1]],
                    n,
                    [1.0; 4],
                    0.75,
                    0.0,
                );
            }
        }
    }

    MeshAsset::finish_full(
        id,
        "foliage",
        "card tree",
        CoordSpace::ManifoldZUp,
        single_root(),
        vec![pb.finish()],
        Vec::new(),
        vec![layer],
        3.0,
    )
}

pub fn registry_with(meshes: Vec<MeshAsset>) -> AssetRegistry {
    let mut reg = AssetRegistry::empty();
    for m in meshes {
        reg.add_mesh(m, false).expect("add foliage mesh");
    }
    reg
}

/// 24 x 24 open yard (lid 12) with 30 card trees (3 cells tall) in the middle band (`x = 9..17`).
pub fn thirty_tree_yard() -> (World, Patch, AssetRegistry, Vec<MeshPlacement<'static>>, Camera) {
    let (world, patch) = open_yard(24, 24, 12.0);
    let tree = card_tree_mesh("yard_tree", 8, 0x0040_7EE5);
    let reg = registry_with(vec![tree]);
    let mut rng = Rng::new(0x4030_7EE5);
    let mut placements = Vec::with_capacity(30);
    for i in 0..30u32 {
        let gx = 9 + (i % 6) + (i / 18);
        let gy = 5 + (i / 6) * 3;
        let fx = 0.25 + rng.f32() * 0.5;
        let fy = 0.25 + rng.f32() * 0.5;
        let yaw = rng.f32() * std::f32::consts::TAU;
        placements.push(MeshPlacement {
            mesh_id: "yard_tree",
            pose: Pose::new(patch.at(gx, gy), fx, fy, yaw),
            z_offset: 0.0,
            scale: 1.0,
            ..Default::default()
        });
    }
    let camera = Camera {
        cell: patch.at(2, 12),
        pos: [0.5, 0.5, 1.4],
        yaw: 0.0,
        pitch: -0.05,
        fov_y: 65.0_f32.to_radians(),
        ..Camera::default()
    };
    (world, patch, reg, placements, camera)
}

/// Copy `f` flattened so every static pooled triangle lives in `tris`, with all micro-map words cleared.
pub fn frame_without_micromaps(f: &MeshGpuFrame) -> MeshGpuFrame {
    let mut flat = f.to_flat();
    manifold_assets::opacity_micromap::clear_micromaps(&mut flat.tris);
    flat
}
