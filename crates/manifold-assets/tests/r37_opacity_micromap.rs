//! R37: opacity micro-maps (`uv2.z`) conservative classification, CPU twin agreement, skipped
//! cases, hook wiring, registry recomputation, and CPU timings.

use manifold_assets::bvh::{
    GpuMeshTri, INST_CUTOUT_LEVEL_SHIFT, MeshGpuFrame, RayKind, append_bvh_to_frame, cpu_ray_mesh_in_cell_cutout,
    cpu_ray_mesh_in_cell_layers, omm_cut_out, place_bvh_instance_in_world,
};
use manifold_assets::mesh_texture::{
    CutoutAlpha, LARGE_MESH_TEX_SIZE, MESH_TEX_HUGE_BITS, MESH_TEX_LARGE_BIT, MeshTexClass, cutout_alpha_planes,
    cutout_alpha_planes_up_to, reduce_large_layer,
};
use manifold_assets::opacity_micromap::{
    OMM_MAX_LEVEL, OMM_OPAQUE, OMM_TRANSPARENT, OMM_UNKNOWN, clear_micromaps, fill_micromaps, fill_micromaps_up_to,
    omm_state, omm_sub_triangle, pack_opacity_micromap,
};
use manifold_assets::{
    AnimChannel, AnimationClip, AssetRegistry, ChannelValues, CoordSpace, Interpolation, MESH_TEX_SIZE, MeshAsset,
    MeshImportOptions, MeshNode, PartBuilder, export_glb, load_gltf_path_with_options,
};
use manifold_core::consts::mat;
use manifold_core::world::{LevelMeta, Pose};
use manifold_core::{Rng, WorldBuilder};
use std::collections::BTreeMap;
use std::time::Instant;

fn single_root() -> Vec<MeshNode> {
    vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])]
}

/// Deterministic leaf-sprig RGBA8 texture of `size x size`: a diagonal sprig of broad overlapping
/// leaves with solid opaque interiors, smooth soft alpha fringes, and clear transparent sky corners
/// so both 2-triangle cards and subdivided card trees yield abundant opaque, transparent, and
/// unknown sub-triangles.
fn leaf_atlas(size: u32, seed: u64) -> Vec<u8> {
    let mut rng = Rng::new(seed);
    // Asymmetric cluster along the (0.35, 0.35) -> (0.65, 0.65) diagonal so the inner quadrants
    // around (0.38, 0.38) and (0.62, 0.62) are solidly opaque while the outer corners and opposite
    // diagonal corners are solidly transparent.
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
        let jx = cx + (rng.f32() - 0.5) * 0.02;
        let jy = cy + (rng.f32() - 0.5) * 0.02;
        let g = (115.0 + rng.f32() * 65.0) as u8;
        let r_col = (42.0 + rng.f32() * 32.0) as u8;
        let b_col = (34.0 + rng.f32() * 24.0) as u8;
        leaves.push((jx, jy, rx, ry, [r_col, g, b_col]));
    }
    let side = size as usize;
    let inv = 1.0 / size as f32;
    let mut out = vec![0u8; side * side * 4];
    for y in 0..side {
        let fy = (y as f32 + 0.5) * inv;
        for x in 0..side {
            let fx = (x as f32 + 0.5) * inv;
            let mut best_a = 0.0f32;
            let mut col = [48u8, 128, 40];
            for &(cx, cy, rx, ry, rgb) in &leaves {
                let dx = (fx - cx) / rx;
                let dy = (fy - cy) / ry;
                let d = (dx * dx + dy * dy).sqrt();
                if d < 1.04 {
                    // Smooth anti-aliased fringe over normalized radius [0.94, 1.04].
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

/// 1024-atlas card tree with two cut-out materials (cutoff 0.5 / base alpha 255 and cutoff 0.3 /
/// base alpha 200) plus an opaque trunk box.
fn card_tree_1024(id: &str, cards: usize, seed: u64) -> (MeshAsset, Vec<u8>) {
    let mut rng = Rng::new(seed);
    let tex = leaf_atlas(LARGE_MESH_TEX_SIZE, seed ^ 0x3737_A5A5);

    let mut pb = PartBuilder::new(0);
    // Opaque trunk.
    pb.set_alpha_cutoff(0.0);
    pb.add_box([-0.10, -0.10, 0.0], [0.10, 0.10, 1.3], [0.36, 0.25, 0.16, 1.0], 0.9, 0.0);

    // Cut-out cards using large layer 0.
    pb.set_texture(MESH_TEX_LARGE_BIT);
    for i in 0..cards {
        let second_mat = i % 3 == 0;
        if second_mat {
            pb.set_alpha_cutoff(0.3);
        } else {
            pb.set_alpha_cutoff(0.5);
        }
        let rgba = if second_mat { [0.95, 0.85, 0.90, 200.0 / 255.0] } else { [1.0, 1.0, 1.0, 1.0] };
        let ang = (i as f32 / cards.max(1) as f32) * std::f32::consts::TAU + (rng.f32() - 0.5) * 0.2;
        let (sa, ca) = ang.sin_cos();
        let rad = 0.55 + rng.f32() * 0.40;
        let z0 = 0.95 + rng.f32() * 0.55;
        let z1 = z0 + 0.90 + rng.f32() * 0.45;
        let ox = (rng.f32() - 0.5) * 0.35;
        let oy = (rng.f32() - 0.5) * 0.35;
        let p0 = [ox - ca * rad, oy - sa * rad, z0];
        let p1 = [ox + ca * rad, oy + sa * rad, z0];
        let p2 = [ox + ca * rad, oy + sa * rad, z1];
        let p3 = [ox - ca * rad, oy - sa * rad, z1];
        let n = [-sa, ca, 0.0];
        // Subdivide each card into a 2x2 grid (8 triangles per card) as curved foliage cards do.
        let (u0, v0, u1, v1) = if i % 5 == 0 { (-0.10, 0.05, 1.10, 0.95) } else { (0.0, 0.0, 1.0, 1.0) };
        let lerp3 = |a: [f32; 3], b: [f32; 3], t: f32| {
            [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
        };
        let pt = |s: f32, t: f32| lerp3(lerp3(p0, p1, s), lerp3(p3, p2, s), t);
        let uv_at = |s: f32, t: f32| [u0 + (u1 - u0) * s, v1 + (v0 - v1) * t];
        for gy in 0..2 {
            let t0 = gy as f32 * 0.5;
            let t1 = (gy + 1) as f32 * 0.5;
            for gx in 0..2 {
                let s0 = gx as f32 * 0.5;
                let s1 = (gx + 1) as f32 * 0.5;
                pb.add_quad_uv(
                    [pt(s0, t0), pt(s1, t0), pt(s1, t1), pt(s0, t1)],
                    [uv_at(s0, t0), uv_at(s1, t0), uv_at(s1, t1), uv_at(s0, t1)],
                    n,
                    rgba,
                    0.75,
                    0.0,
                );
            }
        }
    }

    let opts = MeshImportOptions::target_height(2.8).with_texture_size(1024);
    let mut asset = MeshAsset::finish_full_with_options(
        id,
        "foliage",
        "1024 card tree",
        CoordSpace::ManifoldZUp,
        single_root(),
        vec![pb.finish()],
        Vec::new(),
        Vec::new(),
        opts,
    )
    .with_large_textures(vec![tex.clone()]);
    asset.refresh_micromaps();
    (asset, tex)
}

fn card_256(id: &str, seed: u64) -> (MeshAsset, Vec<u8>) {
    let tex = leaf_atlas(MESH_TEX_SIZE, seed ^ 0x2560_3737);
    let mut pb = PartBuilder::new(0);
    pb.set_texture(0);
    pb.set_alpha_cutoff(0.5);
    for gy in 0..2 {
        let z0 = gy as f32 * 0.5;
        let z1 = (gy + 1) as f32 * 0.5;
        let v0 = 1.0 - z0;
        let v1 = 1.0 - z1;
        for gx in 0..2 {
            let s0 = gx as f32 * 0.5;
            let s1 = (gx + 1) as f32 * 0.5;
            let y0 = 0.5 - s0;
            let y1 = 0.5 - s1;
            pb.add_quad_uv(
                [[0.0, y0, z0], [0.0, y1, z0], [0.0, y1, z1], [0.0, y0, z1]],
                [[s0, v0], [s1, v0], [s1, v1], [s0, v1]],
                [-1.0, 0.0, 0.0],
                [1.0; 4],
                0.75,
                0.0,
            );
        }
    }
    let asset = MeshAsset::finish_full(
        id,
        "foliage",
        "256 card",
        CoordSpace::ManifoldZUp,
        single_root(),
        vec![pb.finish()],
        Vec::new(),
        vec![tex.clone()],
        1.0,
    );
    (asset, tex)
}

fn sub_tri_corners(k: u32) -> [(f32, f32); 3] {
    // Invert `k = iv * (8 - iv) + 2 * iu + inverted`.
    let mut iv = 0u32;
    while iv < 4 {
        let row_start = iv * (8 - iv);
        let row_len = 2 * (4 - iv) - 1;
        if k < row_start + row_len {
            let rem = k - row_start;
            let iu = rem / 2;
            let inverted = rem % 2 == 1;
            let c = if !inverted {
                [(iu, iv), (iu + 1, iv), (iu, iv + 1)]
            } else {
                [(iu + 1, iv), (iu, iv + 1), (iu + 1, iv + 1)]
            };
            return c.map(|(a, b)| (a as f32 * 0.25, b as f32 * 0.25));
        }
        iv += 1;
    }
    unreachable!("k = {k} out of range 0..=15")
}

fn point_in_tri_2d(p: (f32, f32), tri: [(f32, f32); 3], eps: f32) -> bool {
    let cross = |a: (f32, f32), b: (f32, f32), c: (f32, f32)| (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0);
    let d0 = cross(tri[0], tri[1], p);
    let d1 = cross(tri[1], tri[2], p);
    let d2 = cross(tri[2], tri[0], p);
    let has_neg = d0 < -eps || d1 < -eps || d2 < -eps;
    let has_pos = d0 > eps || d1 > eps || d2 > eps;
    !(has_neg && has_pos)
}

#[test]
fn sub_triangle_index_covers_the_triangle() {
    let n = 400usize;
    let mut counts = [0u64; 16];
    let mut total = 0u64;
    for iy in 0..n {
        let v = (iy as f32 + 0.5) / n as f32;
        for ix in 0..n {
            let u = (ix as f32 + 0.5) / n as f32;
            if u + v > 1.0 {
                continue;
            }
            let k = omm_sub_triangle(u, v);
            assert!(k < 16, "index out of range: {k} at ({u}, {v})");
            let corners = sub_tri_corners(k);
            assert!(
                point_in_tri_2d((u, v), corners, 1.0e-5),
                "({u}, {v}) mapped to sub-triangle {k} with corners {corners:?}"
            );
            counts[k as usize] += 1;
            total += 1;
        }
    }
    let expected = total as f64 / 16.0;
    for (k, &c) in counts.iter().enumerate() {
        assert!(c > 0, "sub-triangle {k} never occurred");
        let rel_err = ((c as f64 - expected) / expected).abs();
        assert!(
            rel_err <= 0.02,
            "sub-triangle {k} count {c} differs from equal share {expected:.1} by {:.2}%",
            rel_err * 100.0
        );
    }
}

#[test]
fn cutout_alpha_planes_up_to_matches_prefix() {
    for &(size, seed) in &[(MESH_TEX_SIZE, 0x1111u64), (LARGE_MESH_TEX_SIZE, 0x2222u64)] {
        let tex = leaf_atlas(size, seed);
        let full = cutout_alpha_planes(&tex, size);
        for max_level in 0..=3u32 {
            let prefix = cutout_alpha_planes_up_to(&tex, size, max_level);
            assert_eq!(prefix.len(), max_level as usize + 1);
            assert_eq!(prefix.as_slice(), &full[..=max_level as usize], "size={size} max_level={max_level}");
        }
    }
}

fn sample_plane_gpu(plane: &[u8], side: u32, uv: [f32; 2]) -> u8 {
    let s = side as f32;
    let tx = ((uv[0] - uv[0].floor()) * s).floor().clamp(0.0, s - 1.0) as usize;
    let ty = ((uv[1] - uv[1].floor()) * s).floor().clamp(0.0, s - 1.0) as usize;
    plane[ty * side as usize + tx]
}

fn known_fraction(tris: &[GpuMeshTri]) -> (usize, usize, usize, usize) {
    let mut opaque = 0usize;
    let mut transparent = 0usize;
    let mut unknown = 0usize;
    let mut cutout_tris = 0usize;
    for tri in tris {
        if ((tri.material >> 8) & 0xFF) == 0 {
            continue;
        }
        cutout_tris += 1;
        let word = tri.uv2[2].to_bits();
        for k in 0..16 {
            match (word >> (2 * k)) & 3 {
                OMM_OPAQUE => opaque += 1,
                OMM_TRANSPARENT => transparent += 1,
                OMM_UNKNOWN => unknown += 1,
                other => panic!("forbidden OMM state {other} written in word {word:#010x}"),
            }
        }
    }
    (cutout_tris, opaque, transparent, unknown)
}

#[test]
fn words_are_conservative() {
    let (tree, tex_1024) = card_tree_1024("tree_1024", 24, 0x3701);
    let (card, tex_256) = card_256("card_256", 0x3702);

    // Precompute exact GPU planes for 1024 (full + baseline stored-256) and 256.
    let planes_1024 = cutout_alpha_planes(&tex_1024, LARGE_MESH_TEX_SIZE);
    let reduced_256 = reduce_large_layer(&tex_1024, MESH_TEX_SIZE);
    let planes_1024_baseline = cutout_alpha_planes(&reduced_256, MESH_TEX_SIZE);
    let planes_256 = cutout_alpha_planes(&tex_256, MESH_TEX_SIZE);

    let mut rng = Rng::new(0x37_C045_E27A);

    let verify_mesh = |tris: &[GpuMeshTri],
                       plane_sets: &[(&[Vec<u8>], u32)],
                       rng: &mut Rng,
                       label: &str|
     -> (usize, usize, usize) {
        let mut known_opaque = 0usize;
        let mut known_trans = 0usize;
        let mut total_subs = 0usize;
        for (ti, tri) in tris.iter().enumerate() {
            let cutoff_byte = ((tri.material >> 8) & 0xFF) as u8;
            if cutoff_byte == 0 {
                assert_eq!(tri.uv2[2].to_bits(), 0, "{label}: opaque tri {ti} must keep word 0");
                continue;
            }
            let base_a = ((tri.rgba >> 24) & 0xFF) as f32 / 255.0;
            let cutoff = cutoff_byte as f32 / 255.0;
            let word = tri.uv2[2].to_bits();
            for k in 0..16u32 {
                total_subs += 1;
                let state = (word >> (2 * k)) & 3;
                assert_ne!(state, 3, "{label}: state 3 must never be written");
                if state == OMM_UNKNOWN {
                    continue;
                }
                if state == OMM_OPAQUE {
                    known_opaque += 1;
                } else {
                    known_trans += 1;
                }
                let corners = sub_tri_corners(k);
                for _ in 0..2000 {
                    // Uniform point inside sub-triangle k.
                    let mut r1 = rng.f32();
                    let mut r2 = rng.f32();
                    if r1 + r2 > 1.0 {
                        r1 = 1.0 - r1;
                        r2 = 1.0 - r2;
                    }
                    let r0 = 1.0 - r1 - r2;
                    let u = corners[0].0 * r0 + corners[1].0 * r1 + corners[2].0 * r2;
                    let v = corners[0].1 * r0 + corners[1].1 * r1 + corners[2].1 * r2;
                    let uv = tri.uv_at(u, v);
                    for &(planes, base_side) in plane_sets {
                        for (lvl, plane) in planes.iter().enumerate().take(OMM_MAX_LEVEL as usize + 1) {
                            let side = (base_side >> lvl).max(1);
                            let t = sample_plane_gpu(plane, side, uv) as f32 / 255.0;
                            let gpu_cut_out = (base_a * t) < cutoff;
                            let expected_cut_out = state == OMM_TRANSPARENT;
                            assert_eq!(
                                gpu_cut_out, expected_cut_out,
                                "{label} tri {ti} sub {k} lvl {lvl} base_side {base_side} uv {uv:?}: state={state} but base_a={base_a} t={t} cutoff={cutoff}"
                            );
                        }
                    }
                }
            }
        }
        (known_opaque, known_trans, total_subs)
    };

    let (op_1024, tr_1024, tot_1024) = verify_mesh(
        &tree.rest_bvh.tris,
        &[(&planes_1024, LARGE_MESH_TEX_SIZE), (&planes_1024_baseline, MESH_TEX_SIZE)],
        &mut rng,
        "tree_1024",
    );
    let frac_1024 = (op_1024 + tr_1024) as f64 / tot_1024.max(1) as f64;
    assert!(
        frac_1024 >= 0.25,
        "expected >= 25% known sub-triangles on 1024 card tree, got {:.2}% ({op_1024} opaque, {tr_1024} trans / {tot_1024})",
        frac_1024 * 100.0
    );

    let (op_256, tr_256, tot_256) =
        verify_mesh(&card.rest_bvh.tris, &[(&planes_256, MESH_TEX_SIZE)], &mut rng, "card_256");
    let frac_256 = (op_256 + tr_256) as f64 / tot_256.max(1) as f64;
    assert!(
        frac_256 >= 0.25,
        "expected >= 25% known sub-triangles on 256 card, got {:.2}% ({op_256} opaque, {tr_256} trans / {tot_256})",
        frac_256 * 100.0
    );

    // Report comparison across max_level 0, 1, 2.
    println!(
        "R37 known sub-triangles (default max_level={OMM_MAX_LEVEL}): 1024 tree {:.2}% ({op_1024} opaque, {tr_1024} trans / {tot_1024}), 256 card {:.2}% ({op_256} opaque, {tr_256} trans / {tot_256})",
        frac_1024 * 100.0,
        frac_256 * 100.0
    );
    for max_lvl in 0..=2u32 {
        let mut t1024 = tree.rest_bvh.tris.clone();
        fill_micromaps_up_to(&mut t1024, &tree, max_lvl);
        let (_, o1, r1, u1) = known_fraction(&t1024);
        let f1 = (o1 + r1) as f64 / (o1 + r1 + u1).max(1) as f64;

        let mut t256 = card.rest_bvh.tris.clone();
        fill_micromaps_up_to(&mut t256, &card, max_lvl);
        let (_, o2, r2, u2) = known_fraction(&t256);
        let f2 = (o2 + r2) as f64 / (o2 + r2 + u2).max(1) as f64;
        println!(
            "R37 max_level={max_lvl}: 1024 tree known={:.2}% (op={o1}, tr={r1}, unk={u1}) | 256 card known={:.2}% (op={o2}, tr={r2}, unk={u2})",
            f1 * 100.0,
            f2 * 100.0
        );
    }
}

/// Exact ray-triangle intersection (same math as `bvh.rs`) used solely to count how many
/// cut-out candidate alpha tests along test rays are decided by the micro-map word.
fn ray_tri_uv(o: [f32; 3], d: [f32; 3], tri: &GpuMeshTri, t_max: f32) -> Option<(f32, f32, f32)> {
    let cross =
        |a: [f32; 3], b: [f32; 3]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let pvec = cross(d, tri.e2);
    let det = dot(tri.e1, pvec);
    if det.abs() < 1.0e-8 {
        return None;
    }
    let inv_det = 1.0 / det;
    let tvec = [o[0] - tri.v0[0], o[1] - tri.v0[1], o[2] - tri.v0[2]];
    let u = dot(tvec, pvec) * inv_det;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let qvec = cross(tvec, tri.e1);
    let v = dot(d, qvec) * inv_det;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = dot(tri.e2, qvec) * inv_det;
    if t <= 1.0e-5 || t >= t_max {
        return None;
    }
    Some((t, u, v))
}

#[test]
fn twin_with_and_without_words_agree() {
    let (tree, tex_1024) = card_tree_1024("twin_tree", 20, 0x3703);

    let mut wb = WorldBuilder::new();
    let patch = wb.euclidean_room(8, 8, 0.0, 6.0, mat::CONCRETE, mat::PLASTER, mat::SKY, true, 0);
    let world = wb.finish(LevelMeta::default());
    let cell = patch.at(4, 4);

    // Build a hand-built MeshGpuFrame (all triangles in `frame.tris`, no pool).
    let mut frame_with = MeshGpuFrame::default();
    let first_tri = frame_with.tri_count() as u32;
    let (bvh_root, node_count) = append_bvh_to_frame(&mut frame_with, &tree.rest_bvh);
    place_bvh_instance_in_world(
        &mut frame_with,
        &world,
        bvh_root,
        node_count,
        first_tri,
        tree.rest_bvh.aabb_min,
        tree.rest_bvh.aabb_max,
        0,
        Pose::new(cell, 0.5, 0.5, 0.3),
        0.0,
        1.0,
        false,
    );
    assert!(!frame_with.instances.is_empty());

    let mut frame_without = frame_with.clone();
    clear_micromaps(&mut frame_without.tris);

    let empty_small: Vec<&[u8]> = Vec::new();
    let large_slice: Vec<&[u8]> = vec![tex_1024.as_slice()];
    let alpha_1024 = CutoutAlpha::build(&empty_small, &large_slice, LARGE_MESH_TEX_SIZE);

    let mut rng = Rng::new(0x37_7140_2026);
    let mut rays = Vec::with_capacity(20_000);
    for _ in 0..20_000 {
        let ang = rng.f32() * std::f32::consts::TAU;
        let dist = 1.6 + rng.f32() * 1.4;
        let ox = 0.5 + ang.cos() * dist;
        let oy = 0.5 + ang.sin() * dist;
        let oz = 0.2 + rng.f32() * 2.8;
        let tx = 0.5 + (rng.f32() - 0.5) * 1.3;
        let ty = 0.5 + (rng.f32() - 0.5) * 1.3;
        let tz = 0.3 + rng.f32() * 2.4;
        let dx = tx - ox;
        let dy = ty - oy;
        let dz = tz - oz;
        let len = (dx * dx + dy * dy + dz * dz).sqrt().max(1.0e-6);
        rays.push(([ox, oy, oz], [dx / len, dy / len, dz / len]));
    }

    // 1. Level-0 layers twin (`cpu_ray_mesh_in_cell_layers`).
    let mut hits = 0usize;
    for &(o, d) in &rays {
        let a = cpu_ray_mesh_in_cell_layers(&frame_with, &empty_small, &large_slice, cell, o, d, 20.0);
        let b = cpu_ray_mesh_in_cell_layers(&frame_without, &empty_small, &large_slice, cell, o, d, 20.0);
        assert_eq!(a, b, "cpu_ray_mesh_in_cell_layers mismatch for ray o={o:?} d={d:?}");
        if a.is_some() {
            hits += 1;
        }
    }
    assert!(hits > 1000, "too few ray hits ({hits}) on card tree");

    // 2. Physical cutout twin (`cpu_ray_mesh_in_cell_cutout`) at levels 0, 1, 3.
    for level in [0u32, 1, 3] {
        let mut fw = frame_with.clone();
        let mut fo = frame_without.clone();
        for inst in &mut fw.instances {
            inst.meta[2] |= level << INST_CUTOUT_LEVEL_SHIFT;
        }
        for inst in &mut fo.instances {
            inst.meta[2] |= level << INST_CUTOUT_LEVEL_SHIFT;
        }
        for &(o, d) in &rays {
            let a = cpu_ray_mesh_in_cell_cutout(&fw, &alpha_1024, cell, o, d, 20.0, RayKind::Primary);
            let b = cpu_ray_mesh_in_cell_cutout(&fo, &alpha_1024, cell, o, d, 20.0, RayKind::Primary);
            assert_eq!(a, b, "cpu_ray_mesh_in_cell_cutout mismatch at level {level} for ray o={o:?} d={d:?}");
        }
    }

    // Count how many cut-out candidate alpha tests over the 20,000 rays are decided by the OMM word.
    let inst = frame_with.instances.iter().find(|i| i.cell == cell).expect("tree instance in cell");
    let mut cand_total = 0u64;
    let mut cand_decided = 0u64;
    let mut cand_opaque = 0u64;
    let mut cand_trans = 0u64;
    let r0 = inst.c2l_row0;
    let r1 = inst.c2l_row1;
    let r2 = inst.c2l_row2;
    for &(o, d) in &rays {
        let lo = [
            r0[0] * o[0] + r0[1] * o[1] + r0[2] * o[2] + r0[3],
            r1[0] * o[0] + r1[1] * o[1] + r1[2] * o[2] + r1[3],
            r2[0] * o[0] + r2[1] * o[1] + r2[2] * o[2] + r2[3],
        ];
        let ld = [
            r0[0] * d[0] + r0[1] * d[1] + r0[2] * d[2],
            r1[0] * d[0] + r1[1] * d[1] + r1[2] * d[2],
            r2[0] * d[0] + r2[1] * d[1] + r2[2] * d[2],
        ];
        for tri in &frame_with.tris {
            if ((tri.material >> 8) & 0xFF) == 0 {
                continue;
            }
            if let Some((_, u, v)) = ray_tri_uv(lo, ld, tri, 20.0) {
                cand_total += 1;
                match omm_cut_out(tri, u, v, 0) {
                    Some(false) => {
                        cand_decided += 1;
                        cand_opaque += 1;
                    }
                    Some(true) => {
                        cand_decided += 1;
                        cand_trans += 1;
                    }
                    None => {}
                }
            }
        }
    }
    let decided_pct = (cand_decided as f64 / cand_total.max(1) as f64) * 100.0;
    println!(
        "R37 CPU twin candidate alpha tests (20,000 rays, {hits} hits): {cand_decided}/{cand_total} decided by OMM ({decided_pct:.2}%: {cand_opaque} opaque, {cand_trans} transparent)"
    );
    assert!(cand_total > 10_000 && decided_pct > 25.0);
}

#[test]
fn skipped_cases_keep_zero() {
    let tex_256 = leaf_atlas(MESH_TEX_SIZE, 0x3704);

    // 1. Animated mesh (both rest_bvh and posed_triangles keep word 0).
    let mut pb = PartBuilder::new(0);
    pb.set_texture(0);
    pb.set_alpha_cutoff(0.5);
    pb.add_quad_uv(
        [[0.0, 0.5, 0.0], [0.0, -0.5, 0.0], [0.0, -0.5, 1.0], [0.0, 0.5, 1.0]],
        [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
        [-1.0, 0.0, 0.0],
        [1.0; 4],
        0.75,
        0.0,
    );
    let anim = AnimationClip {
        name: "sway".into(),
        duration: 1.0,
        channels: vec![AnimChannel {
            node_idx: 0,
            times: vec![0.0, 1.0],
            values: ChannelValues::Translation(vec![[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]]),
            interpolation: Interpolation::Linear,
        }],
    };
    let anim_mesh = MeshAsset::finish_full(
        "anim_card",
        "foliage",
        "animated",
        CoordSpace::ManifoldZUp,
        single_root(),
        vec![pb.finish()],
        vec![anim],
        vec![tex_256.clone()],
        1.0,
    );
    assert!(anim_mesh.rest_bvh.tris.iter().all(|t| t.uv2[2].to_bits() == 0), "animated rest_bvh must keep word 0");
    assert!(
        anim_mesh.posed_triangles(0, 0.25).iter().all(|t| t.uv2[2].to_bits() == 0),
        "animated posed_triangles must keep word 0"
    );

    // 2. Mesh naming shared layers (owns no textures of its own).
    let mut pb_shared = PartBuilder::new(0);
    pb_shared.set_texture(0);
    pb_shared.set_alpha_cutoff(0.5);
    pb_shared.add_quad_uv(
        [[0.0, 0.5, 0.0], [0.0, -0.5, 0.0], [0.0, -0.5, 1.0], [0.0, 0.5, 1.0]],
        [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
        [-1.0, 0.0, 0.0],
        [1.0; 4],
        0.75,
        0.0,
    );
    let shared_mesh = MeshAsset::finish_full(
        "shared_card",
        "foliage",
        "shared",
        CoordSpace::ManifoldZUp,
        single_root(),
        vec![pb_shared.finish()],
        Vec::new(),
        Vec::new(),
        1.0,
    );
    assert!(shared_mesh.rest_bvh.tris.iter().all(|t| t.uv2[2].to_bits() == 0), "shared-layer mesh must keep word 0");
    let mut reg = AssetRegistry::empty();
    let _ = reg.add_texture_layer(tex_256.clone()).unwrap();
    reg.add_mesh(shared_mesh, false).unwrap();
    let reg_shared = reg.mesh("shared_card").unwrap();
    // Once registered, the registry holds the shared layer's pixels: the words are filled (#148).
    assert!(
        reg_shared.rest_bvh.tris.iter().all(|t| t.uv2[2].to_bits() != 0),
        "registered shared-layer mesh must get micro-map words"
    );

    // 3. Opaque mesh (cutoff 0).
    let mut pb_opaque = PartBuilder::new(0);
    pb_opaque.set_texture(0);
    pb_opaque.set_alpha_cutoff(0.0);
    pb_opaque.add_quad_uv(
        [[0.0, 0.5, 0.0], [0.0, -0.5, 0.0], [0.0, -0.5, 1.0], [0.0, 0.5, 1.0]],
        [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
        [-1.0, 0.0, 0.0],
        [1.0; 4],
        0.75,
        0.0,
    );
    let opaque_mesh = MeshAsset::finish_full(
        "opaque_card",
        "foliage",
        "opaque",
        CoordSpace::ManifoldZUp,
        single_root(),
        vec![pb_opaque.finish()],
        Vec::new(),
        vec![tex_256.clone()],
        1.0,
    );
    assert!(opaque_mesh.rest_bvh.tris.iter().all(|t| t.uv2[2].to_bits() == 0), "opaque mesh must keep word 0");

    // 4. Class-11 (huge) triangle and 5. NaN UV triangle.
    let (card, _) = card_256("edge_cases", 0x3705);
    let mut synth = card.rest_bvh.tris.clone();
    assert!(synth.iter().any(|t| t.uv2[2].to_bits() != 0), "baseline card must have non-zero words");
    let mut class11_tri = synth[0];
    class11_tri.tex_layer = MESH_TEX_HUGE_BITS;
    let mut nan_uv_tri = synth[0];
    nan_uv_tri.uv01[0] = f32::NAN;
    let mut out_of_range_uv_tri = synth[0];
    out_of_range_uv_tri.uv2[1] = 5000.0;
    synth = vec![class11_tri, nan_uv_tri, out_of_range_uv_tri];
    fill_micromaps(&mut synth, &card);
    assert_eq!(synth[0].uv2[2].to_bits(), 0, "class-11 triangle must keep word 0");
    assert_eq!(synth[1].uv2[2].to_bits(), 0, "NaN UV triangle must keep word 0");
    assert_eq!(synth[2].uv2[2].to_bits(), 0, "out-of-range UV triangle must keep word 0");
    assert_eq!(omm_state(&synth[0], 0.25, 0.25), OMM_UNKNOWN);
}

#[test]
fn hook_fills_the_rest_pose() {
    let (tree, _) = card_tree_1024("hook_tree", 16, 0x3706);

    // Build a fresh cleared copy of the rest triangles and run both `pack_opacity_micromap` and
    // `fill_micromaps` on it.
    let mut via_hook = tree.rest_bvh.tris.clone();
    clear_micromaps(&mut via_hook);
    pack_opacity_micromap(&mut via_hook, &tree);

    let mut via_fill = tree.rest_bvh.tris.clone();
    clear_micromaps(&mut via_fill);
    fill_micromaps(&mut via_fill, &tree);

    assert_eq!(via_hook.len(), tree.rest_bvh.tris.len());
    let key_of = |t: &GpuMeshTri| -> ([u32; 6], u32, u32, u32) {
        (
            [
                t.uv01[0].to_bits(),
                t.uv01[1].to_bits(),
                t.uv01[2].to_bits(),
                t.uv01[3].to_bits(),
                t.uv2[0].to_bits(),
                t.uv2[1].to_bits(),
            ],
            t.tex_layer,
            t.material,
            t.rgba,
        )
    };
    let mut expected_words: BTreeMap<([u32; 6], u32, u32, u32), u32> = BTreeMap::new();
    let mut nonzero = 0usize;
    for (h, f) in via_hook.iter().zip(via_fill.iter()) {
        assert_eq!(h.uv2[2].to_bits(), f.uv2[2].to_bits(), "hook must match fill_micromaps");
        let w = h.uv2[2].to_bits();
        if w != 0 {
            nonzero += 1;
        }
        expected_words.insert(key_of(h), w);
    }
    assert!(nonzero > 0, "card tree must have non-zero micro-map words");
    for tri in &tree.rest_bvh.tris {
        let exp = expected_words[&key_of(tri)];
        assert_eq!(tri.uv2[2].to_bits(), exp, "rest_bvh triangle must carry exact hook word");
    }
}

#[test]
fn registry_recomputes_with_final_layers() {
    let tex_256 = leaf_atlas(MESH_TEX_SIZE, 0x3707);
    let tex_1024 = leaf_atlas(LARGE_MESH_TEX_SIZE, 0x3708);

    // 1. Built with finish_full (no layers yet -> words 0), then push_texture, then add_mesh.
    let build_delayed = || {
        let mut pb = PartBuilder::new(0);
        pb.set_texture(0);
        pb.set_alpha_cutoff(0.5);
        pb.add_quad_uv(
            [[0.0, 0.5, 0.0], [0.0, -0.5, 0.0], [0.0, -0.5, 1.0], [0.0, 0.5, 1.0]],
            [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
            [-1.0, 0.0, 0.0],
            [1.0; 4],
            0.75,
            0.0,
        );
        let mut mesh = MeshAsset::finish_full(
            "delayed_card",
            "foliage",
            "delayed",
            CoordSpace::ManifoldZUp,
            single_root(),
            vec![pb.finish()],
            Vec::new(),
            Vec::new(),
            1.0,
        );
        assert!(mesh.rest_bvh.tris.iter().all(|t| t.uv2[2].to_bits() == 0), "no layer yet -> word 0");
        let local = mesh.push_texture(tex_256.clone()).unwrap();
        assert_eq!(local, 0);
        assert!(mesh.rest_bvh.tris.iter().all(|t| t.uv2[2].to_bits() == 0), "push_texture alone does not rebuild");

        let mut reg = AssetRegistry::empty();
        // Add a dummy layer first so the mesh's tex_base becomes 1 (non-zero rebase test).
        let _ = reg.add_texture_layer(vec![255u8; (MESH_TEX_SIZE * MESH_TEX_SIZE * 4) as usize]).unwrap();
        reg.add_mesh(mesh, false).unwrap();
        let stored = reg.mesh("delayed_card").unwrap();
        assert_eq!(stored.tex_base, 1);
        let words: Vec<u32> = stored.rest_bvh.tris.iter().map(|t| t.uv2[2].to_bits()).collect();
        assert!(words.iter().any(|&w| w != 0), "registry add_mesh must recompute non-zero words");
        words
    };
    let run1 = build_delayed();
    let run2 = build_delayed();
    assert_eq!(run1, run2, "registry recomputation must be deterministic");

    // 2. with_large_textures clears stale words; refresh_micromaps recomputes them.
    let (mut tree, _) = card_tree_1024("cleared_tree", 8, 0x3709);
    assert!(tree.rest_bvh.tris.iter().any(|t| t.uv2[2].to_bits() != 0));
    tree = tree.with_large_textures(vec![tex_1024]);
    assert!(
        tree.rest_bvh.tris.iter().all(|t| t.uv2[2].to_bits() == 0),
        "with_large_textures must clear stale micro-map words"
    );
    tree.refresh_micromaps();
    assert!(tree.rest_bvh.tris.iter().any(|t| t.uv2[2].to_bits() != 0), "refresh_micromaps must recompute words");
    // Also verify class-10 layer resolves cleanly through MeshTexClass::Large after add_mesh.
    let mut reg = AssetRegistry::empty();
    reg.add_mesh(tree, false).unwrap();
    let reg_tree = reg.mesh("cleared_tree").unwrap();
    assert!(
        reg_tree
            .rest_bvh
            .tris
            .iter()
            .any(|t| { t.tex_layer == MeshTexClass::Large.word(0) && t.uv2[2].to_bits() != 0 })
    );
}

#[test]
#[ignore = "CPU timing benchmark for R37; run in --release with -- --ignored --nocapture"]
fn r37_cpu_timings() {
    // 1. 2,000 cut-out triangles on a 1024 atlas (`250` 2x2 cards = 2,000 cut-out triangles + 12 trunk tris).
    let (tree, _) = card_tree_1024("bench_tree_2k", 250, 0x37_2000);
    let cutout_count = tree.rest_bvh.tris.iter().filter(|t| ((t.material >> 8) & 0xFF) > 0).count();
    assert_eq!(cutout_count, 2000);

    let mut fill_ms = Vec::new();
    for _ in 0..7 {
        let mut tris = tree.rest_bvh.tris.clone();
        clear_micromaps(&mut tris);
        let t0 = Instant::now();
        fill_micromaps(&mut tris, &tree);
        fill_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    fill_ms.sort_by(|a, b| a.total_cmp(b));
    println!(
        "R37 fill_micromaps (2,000 cut-out tris, 1024 atlas): median={:.3} ms (all: {fill_ms:.3?})",
        fill_ms[fill_ms.len() / 2]
    );

    // 2. AssetRegistry::builtin_starter().
    let mut starter_ms = Vec::new();
    for _ in 0..5 {
        let t0 = Instant::now();
        let reg = AssetRegistry::builtin_starter();
        std::hint::black_box(reg.meshes().len());
        starter_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    starter_ms.sort_by(|a, b| a.total_cmp(b));
    println!(
        "R37 AssetRegistry::builtin_starter(): median={:.2} ms (all: {starter_ms:.2?})",
        starter_ms[starter_ms.len() / 2]
    );

    // 3. load_gltf_path on exported 2,000-tri 1024 card tree GLB (both 1024 and default 256 texture_size).
    let tmp = std::env::temp_dir().join(format!("manifold_r37_tree_2k_{}.glb", std::process::id()));
    let glb = export_glb(&tree);
    std::fs::write(&tmp, &glb).expect("write temp glb");
    let opts_1024 = MeshImportOptions::target_height(2.8).with_texture_size(1024);
    let mut import_1024_ms = Vec::new();
    for _ in 0..5 {
        let t0 = Instant::now();
        let loaded = load_gltf_path_with_options("bench_tree_2k", &tmp, &opts_1024).expect("load_gltf_path 1024");
        std::hint::black_box((loaded.rest_bvh.tris.len(), loaded.large_textures.len()));
        import_1024_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let opts_256 = MeshImportOptions::target_height(2.8);
    let mut import_256_ms = Vec::new();
    for _ in 0..5 {
        let t0 = Instant::now();
        let loaded = load_gltf_path_with_options("bench_tree_2k", &tmp, &opts_256).expect("load_gltf_path 256");
        assert!(loaded.rest_bvh.tris.iter().any(|t| t.uv2[2].to_bits() != 0));
        std::hint::black_box((loaded.rest_bvh.tris.len(), loaded.textures.len()));
        import_256_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let _ = std::fs::remove_file(&tmp);
    import_1024_ms.sort_by(|a, b| a.total_cmp(b));
    import_256_ms.sort_by(|a, b| a.total_cmp(b));
    println!(
        "R37 load_gltf_path (2,000-tri card tree GLB, tex=1024): median={:.2} ms (all: {import_1024_ms:.2?})",
        import_1024_ms[import_1024_ms.len() / 2]
    );
    println!(
        "R37 load_gltf_path (2,000-tri card tree GLB, tex=256):  median={:.2} ms (all: {import_256_ms:.2?})",
        import_256_ms[import_256_ms.len() / 2]
    );
}
