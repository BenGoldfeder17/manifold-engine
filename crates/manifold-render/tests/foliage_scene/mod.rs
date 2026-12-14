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

/// Generate a deterministic leaf-blob alpha-cutout RGBA8 layer of `size_px x size_px` (~40% opaque
/// coverage with soft alpha edges).
pub fn leaf_blob_layer(size_px: u32, seed: u64) -> Vec<u8> {
    let mut rng = Rng::new(seed);
    let n_blobs = 48usize;
    let mut blobs = Vec::with_capacity(n_blobs);
    for _ in 0..n_blobs {
        let cx = rng.f32();
        let cy = rng.f32();
        let r = 0.055 + rng.f32() * 0.065;
        let g = (115.0 + rng.f32() * 65.0) as u8;
        let r_col = (42.0 + rng.f32() * 35.0) as u8;
        let b_col = (36.0 + rng.f32() * 28.0) as u8;
        blobs.push((cx, cy, r, [r_col, g, b_col]));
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
            for &(cx, cy, r, rgb) in &blobs {
                let mut dx = (fx - cx).abs();
                if dx > 0.5 {
                    dx = 1.0 - dx;
                }
                let mut dy = (fy - cy).abs();
                if dy > 0.5 {
                    dy = 1.0 - dy;
                }
                let d = (dx * dx + dy * dy).sqrt();
                if d < r * 1.15 {
                    // Smooth edge over the outer 15% of radius.
                    let t = ((r * 1.15 - d) / (r * 0.30)).clamp(0.0, 1.0);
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
        pb.add_quad_uv([p0, p1, p2, p3], [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]], n, [1.0; 4], 0.75, 0.0);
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

/// Copy `f` flattened so every static pooled triangle lives in `tris`, ready for `clear_micromaps`.
pub fn frame_without_micromaps(f: &MeshGpuFrame) -> MeshGpuFrame {
    let mut flat = f.to_flat();
    for t in &mut flat.tris {
        t.uv2[2] = 0.0;
    }
    flat
}
