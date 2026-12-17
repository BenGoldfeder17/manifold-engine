//! Issue 161, second half: the boxes of an alpha-card mesh's direction-ordered BVH are clipped to
//! the parts of its cards a ray can stop on (`bvh_clip`), so rays through the transparent margins
//! of the cards skip them. Every walk must still find the same nearest hit, at every cut-out level.

use manifold_assets::bvh::{
    BVH_SENTINEL, BuiltBvh, GpuBvhNode, GpuMeshInst, GpuMeshTri, MAX_LEAF_TRIS, RayKind, cpu_ray_mesh_in_cell_cutout,
    tri_alpha_at_level,
};
use manifold_assets::bvh_clip::{CLIPPED_BVH_COPIES, clip_and_order_bvh, clipped_tri_box, pool_node_budget};
use manifold_assets::bvh_ordered::{BVH_ORDER_VARIANTS, order_bvh_by_octant, ordered_bvh_entry, ray_octant};
use manifold_assets::mesh_texture::CutoutAlpha;
use manifold_assets::realism_kit::{KitGroup, KitOptions, KitProfile, MemorySink, generate_into};
use manifold_assets::starter::MeshPlacement;
use manifold_assets::{
    AssetRegistry, INST_CUTOUT_LEVEL_SHIFT, INST_FLAG_CLIPPED_BVH, INST_FLAG_ORDERED_BVH, MeshAsset, MeshImportOptions,
    load_gltf_bytes_with_options,
};
use manifold_core::consts::mat;
use manifold_core::world::{LevelMeta, Pose};
use manifold_core::{Rng, WorldBuilder};
use std::sync::Arc;

#[derive(Clone, Copy, Default)]
struct Walk {
    nodes: u64,
    tris: u64,
    hit: Option<f32>,
}

fn slab(o: [f32; 3], d: [f32; 3], lo: [f32; 3], hi: [f32; 3], t_max: f32) -> bool {
    let (mut t0, mut t1) = (1.0e-5f32, t_max);
    for a in 0..3 {
        if d[a].abs() < 1.0e-9 {
            if o[a] < lo[a] || o[a] > hi[a] {
                return false;
            }
        } else {
            let inv = 1.0 / d[a];
            let (x, y) = ((lo[a] - o[a]) * inv, (hi[a] - o[a]) * inv);
            t0 = t0.max(x.min(y));
            t1 = t1.min(x.max(y));
        }
    }
    t0 <= t1
}

fn tri_hit(o: [f32; 3], d: [f32; 3], t: &GpuMeshTri, t_max: f32) -> Option<(f32, f32, f32)> {
    let cross =
        |a: [f32; 3], b: [f32; 3]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let p = cross(d, t.e2);
    let det = dot(t.e1, p);
    if det.abs() < 1.0e-9 {
        return None;
    }
    let inv = 1.0 / det;
    let s = [o[0] - t.v0[0], o[1] - t.v0[1], o[2] - t.v0[2]];
    let u = dot(s, p) * inv;
    let q = cross(s, t.e1);
    let v = dot(d, q) * inv;
    let dist = dot(t.e2, q) * inv;
    (u >= 0.0 && v >= 0.0 && u + v <= 1.0 && dist > 1.0e-5 && dist < t_max).then_some((dist, u, v))
}

/// The walk every shader does, from node `root`: nearest accepted hit and what it cost.
fn walk(
    nodes: &[GpuBvhNode],
    tris: &[GpuMeshTri],
    root: u32,
    o: [f32; 3],
    d: [f32; 3],
    cut_out: &dyn Fn(&GpuMeshTri, f32, f32) -> bool,
) -> Walk {
    let mut w = Walk::default();
    let mut best = f32::INFINITY;
    let mut node = root;
    while node != BVH_SENTINEL {
        let n = nodes[node as usize];
        w.nodes += 1;
        if !slab(o, d, n.aabb_min, n.aabb_max, best) {
            node = n.miss_skip;
            continue;
        }
        let count = (n.leaf_info >> 24).min(MAX_LEAF_TRIS);
        if count == 0 {
            node += 1;
            continue;
        }
        let first = n.leaf_info & 0x00FF_FFFF;
        for ti in first..first + count {
            w.tris += 1;
            let tri = &tris[ti as usize];
            if let Some((t, u, v)) = tri_hit(o, d, tri, best)
                && !cut_out(tri, u, v)
            {
                best = t;
                w.hit = Some(t);
            }
        }
        node = n.miss_skip;
    }
    w
}

/// Checks that nodes `[base, base + n)` are a threaded pre-order tree whose leaves are `leaves`
/// (sorted), and returns, per leaf, its box.
fn leaf_boxes(nodes: &[GpuBvhNode], base: usize, n: usize) -> Vec<(u32, [f32; 3], [f32; 3])> {
    fn visit(nodes: &[GpuBvhNode], i: usize, end: u32, out: &mut Vec<(u32, [f32; 3], [f32; 3])>) -> usize {
        let node = nodes[i];
        assert_eq!(node.miss_skip, end, "node {i} skips to the end of its subtree");
        if node.leaf_info >> 24 > 0 {
            out.push((node.leaf_info, node.aabb_min, node.aabb_max));
            return i + 1;
        }
        let (first, second) = (i + 1, nodes[i + 1].miss_skip as usize);
        assert_eq!(visit(nodes, first, second as u32, out), second);
        for c in [first, second] {
            for a in 0..3 {
                assert!(node.aabb_min[a] <= nodes[c].aabb_min[a] && node.aabb_max[a] >= nodes[c].aabb_max[a]);
            }
        }
        let after = visit(nodes, second, end, out);
        if end != BVH_SENTINEL {
            assert_eq!(after, end as usize);
        }
        after
    }
    let mut out = Vec::new();
    assert_eq!(visit(nodes, base, BVH_SENTINEL, &mut out), base + n);
    out.sort_by_key(|l| l.0);
    out
}

fn kit_tree(profile: KitProfile) -> MeshAsset {
    let mut sink = MemorySink::default();
    let opts = KitOptions { seed: 1, profile, groups: vec![KitGroup::Trees] };
    let manifest = generate_into(&opts, &mut sink).expect("generate trees");
    let entry = manifest.meshes.iter().find(|m| m.name == "kit_tree_00").unwrap();
    let import = MeshImportOptions::real_scale().keep_origin().with_texture_size(1024);
    load_gltf_bytes_with_options("tree", sink.files.get(&entry.file).unwrap(), &import).unwrap()
}

/// A registry holding the kit tree, and its rest BVH.
fn tree_registry(profile: KitProfile) -> (AssetRegistry, BuiltBvh) {
    let mut reg = AssetRegistry::empty();
    reg.add_mesh(kit_tree(profile), false).unwrap();
    let rest = reg.mesh("tree").unwrap().rest_bvh_ref().expect("a static mesh").clone();
    (reg, rest)
}

fn alpha_of(reg: &AssetRegistry) -> CutoutAlpha {
    let small: &[Arc<[u8]>] = &reg.mesh_textures;
    let large: &[Arc<[u8]>] = &reg.large_mesh_textures;
    CutoutAlpha::build(small, large, 1024)
}

/// Rays from all around the crown through points inside it.
fn crown_rays(bvh: &BuiltBvh, n: usize, seed: u64) -> Vec<([f32; 3], [f32; 3])> {
    let (lo, hi) = (bvh.aabb_min, bvh.aabb_max);
    let radius = (0..3).map(|a| hi[a] - lo[a]).fold(0.0f32, f32::max);
    let crown_lo_z = lo[2] + 0.45 * (hi[2] - lo[2]);
    let mut rng = Rng::new(seed);
    (0..n)
        .map(|_| {
            let dir = loop {
                let v = [rng.f32() * 2.0 - 1.0, rng.f32() * 2.0 - 1.0, rng.f32() * 1.2 - 0.6];
                let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
                if len > 0.2 && len <= 1.0 {
                    break v.map(|c| c / len);
                }
            };
            let target = [
                lo[0] + rng.f32() * (hi[0] - lo[0]),
                lo[1] + rng.f32() * (hi[1] - lo[1]),
                crown_lo_z + rng.f32() * (hi[2] - crown_lo_z),
            ];
            ([0, 1, 2].map(|a| target[a] - dir[a] * radius * 1.5), dir)
        })
        .collect()
}

/// An instance of a clipped BVH at node 0 drawn at cut-out `level`.
fn clipped_inst(node_count: usize, level: u32) -> GpuMeshInst {
    let mut inst: GpuMeshInst = bytemuck::Zeroable::zeroed();
    inst.meta[1] = node_count as u32;
    inst.meta[2] = INST_FLAG_ORDERED_BVH | INST_FLAG_CLIPPED_BVH | (level << INST_CUTOUT_LEVEL_SHIFT);
    inst
}

/// Every point of a triangle that some ray may stop on at cut-out levels 0 and 1 lies in its
/// clipped box, and the clipped box lies in the full one.
#[test]
fn clipped_boxes_hold_every_point_a_ray_can_stop_on() {
    let (reg, rest) = tree_registry(KitProfile::Quick);
    let alpha = alpha_of(&reg);
    let mut rng = Rng::new(0x161_C11F);
    let (mut clipped, mut kept_points) = (0usize, 0usize);
    let area = |(lo, hi): ([f32; 3], [f32; 3])| {
        let d = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
        f64::from(d[0] * d[1] + d[1] * d[2] + d[2] * d[0])
    };
    let (mut full_area, mut clip_area) = (0.0f64, 0.0f64);
    for tri in &rest.tris {
        let full = tri.aabb();
        let clip = clipped_tri_box(tri);
        assert!((0..3).all(|a| full.0[a] <= clip.0[a] && clip.1[a] <= full.1[a]), "inside the full box");
        clipped += usize::from(clip != full);
        full_area += area(full);
        clip_area += area(clip);
        let cutoff = tri.alpha_cutoff();
        for _ in 0..48 {
            let (mut u, mut v) = (rng.f32(), rng.f32());
            if u + v > 1.0 {
                (u, v) = (1.0 - u, 1.0 - v);
            }
            let stops = |level| cutoff <= 0.0 || tri_alpha_at_level(tri, &alpha, u, v, level) >= cutoff;
            if stops(0) || stops(1) {
                kept_points += 1;
                let p = [0, 1, 2].map(|a| tri.v0[a] + tri.e1[a] * u + tri.e2[a] * v);
                assert!((0..3).all(|a| clip.0[a] <= p[a] && p[a] <= clip.1[a]), "a point rays stop on is outside");
            }
        }
    }
    println!(
        "issue 161: {clipped} of {} kit-tree triangles clipped; clipped boxes have {:.1} % of the full boxes' area",
        rest.tris.len(),
        100.0 * clip_area / full_area
    );
    // The bark is opaque; the leaf cards have transparent margins.
    assert!(kept_points > 1_000 && clipped * 5 > rest.tris.len(), "{clipped} triangles clipped");
    assert!(clip_area < 0.85 * full_area);
}

/// The sixteen copies are threaded trees over the same leaves; the clipped ones are exact for
/// cut-out levels 0 and 1, the full ones for every level, and the entry picks the right one.
#[test]
fn every_copy_finds_the_same_nearest_hit_at_its_levels() {
    let (reg, rest) = tree_registry(KitProfile::Quick);
    let clipped = clip_and_order_bvh(&rest).expect("the kit tree's cards have transparent margins");
    assert_eq!(clipped.nodes.len() % CLIPPED_BVH_COPIES as usize, 0);
    assert_eq!(clipped.tris.len(), rest.tris.len());
    assert_eq!((clipped.aabb_min, clipped.aabb_max), (rest.aabb_min, rest.aabb_max), "full bounds");
    let mut sorted_order = clipped.order.clone();
    sorted_order.sort_unstable();
    assert_eq!(sorted_order, (0..rest.tris.len() as u32).collect::<Vec<_>>(), "every triangle once");

    // Structure: every copy covers the same leaves; clipped copies hold their triangles' clipped
    // boxes, full copies their full boxes.
    let n = clipped.nodes.len() / CLIPPED_BVH_COPIES as usize;
    let reference = leaf_boxes(&clipped.nodes, 0, n);
    for copy in 0..CLIPPED_BVH_COPIES as usize {
        let leaves = leaf_boxes(&clipped.nodes, copy * n, n);
        assert_eq!(leaves.iter().map(|l| l.0).collect::<Vec<_>>(), reference.iter().map(|l| l.0).collect::<Vec<_>>());
        for &(info, lo, hi) in &leaves {
            let first = (info & 0x00FF_FFFF) as usize;
            for tri in &clipped.tris[first..first + (info >> 24) as usize] {
                let b = if copy < BVH_ORDER_VARIANTS as usize { clipped_tri_box(tri) } else { tri.aabb() };
                assert!((0..3).all(|a| lo[a] <= b.0[a] && b.1[a] <= hi[a]), "copy {copy} leaf box");
            }
        }
    }

    // Hits: the fixed-order rest tree against the copy the entry picks, at several levels.
    let alpha = alpha_of(&reg);
    let rays = crown_rays(&rest, 3_000, 0x161_C0B1);
    for level in [0u32, 1, 2, 3, 5] {
        let cut_out = |tri: &GpuMeshTri, u: f32, v: f32| {
            tri.alpha_cutoff() > 0.0 && tri_alpha_at_level(tri, &alpha, u, v, level) < tri.alpha_cutoff()
        };
        let inst = clipped_inst(clipped.nodes.len(), level);
        let (mut hits, mut wrong_if_clipped) = (0, 0);
        for &(o, d) in &rays {
            let a = walk(&rest.nodes, &rest.tris, 0, o, d, &cut_out);
            let root = ordered_bvh_entry(&inst, d);
            let expect_copy = ray_octant(d) + if level > 1 { BVH_ORDER_VARIANTS } else { 0 };
            assert_eq!(root as usize, expect_copy as usize * n, "entry at level {level}");
            let b = walk(&clipped.nodes, &clipped.tris, root, o, d, &cut_out);
            assert_eq!(a.hit.map(f32::to_bits), b.hit.map(f32::to_bits), "level {level}: same nearest hit");
            hits += usize::from(a.hit.is_some());
            if level > 1 {
                let c = walk(&clipped.nodes, &clipped.tris, ray_octant(d) * n as u32, o, d, &cut_out);
                wrong_if_clipped += usize::from(c.hit.map(f32::to_bits) != a.hit.map(f32::to_bits));
            }
        }
        assert!(hits > 750, "level {level}: {hits} of {} rays hit", rays.len());
        println!("level {level}: {hits} hits; the clipped copies would get {wrong_if_clipped} of them wrong");
    }
}

/// The case of the issue: crown rays test fewer boxes and triangles with the clipped copies than
/// with the merely ordered ones.
#[test]
fn crown_rays_test_fewer_boxes_and_triangles() {
    let profile = if std::env::var_os("ISSUE_161_FULL").is_some() { KitProfile::Full } else { KitProfile::Quick };
    let (reg, rest) = tree_registry(profile);
    let ordered = order_bvh_by_octant(&rest).unwrap();
    let clipped = clip_and_order_bvh(&rest).unwrap();
    let alpha = alpha_of(&reg);
    let cut_out = |tri: &GpuMeshTri, u: f32, v: f32| {
        tri.alpha_cutoff() > 0.0 && tri_alpha_at_level(tri, &alpha, u, v, 0) < tri.alpha_cutoff()
    };
    let rays = crown_rays(&rest, 6_000, 0x161_7EE5);
    let mut tot = [Walk::default(); 3];
    for &(o, d) in &rays {
        let ws = [
            walk(&rest.nodes, &rest.tris, 0, o, d, &cut_out),
            walk(&ordered.nodes, &ordered.tris, ray_octant(d) * rest.nodes.len() as u32, o, d, &cut_out),
            walk(
                &clipped.nodes,
                &clipped.tris,
                ordered_bvh_entry(&clipped_inst(clipped.nodes.len(), 0), d),
                o,
                d,
                &cut_out,
            ),
        ];
        assert_eq!(ws[0].hit.map(f32::to_bits), ws[2].hit.map(f32::to_bits));
        for (t, w) in tot.iter_mut().zip(ws) {
            t.nodes += w.nodes;
            t.tris += w.tris;
        }
    }
    let per = |w: Walk| format!("{:.1} boxes / {:.1} triangles", w.nodes as f64 / 6e3, w.tris as f64 / 6e3);
    println!(
        "issue 161 crown rays ({} tris): fixed order {}, ordered {}, ordered and clipped {}",
        rest.tris.len(),
        per(tot[0]),
        per(tot[1]),
        per(tot[2])
    );
    // Quick tree: about 17 % fewer box and 32 % fewer triangle tests than ordered alone; the
    // kit's full-size trees (ISSUE_161_FULL=1) about 29 % and 39 % (53 % and 64 % fewer than the
    // fixed order).
    assert!((tot[2].nodes as f64) < tot[1].nodes as f64 * 0.9, "box tests: {} vs {}", tot[2].nodes, tot[1].nodes);
    assert!((tot[2].tris as f64) < tot[1].tris as f64 * 0.8, "triangle tests: {} vs {}", tot[2].tris, tot[1].tris);
}

/// The registry's frames: the CPU twin of the physical walks finds the same hits with the clipped
/// layout as with ordering off, whatever cut-out level the renderer stamps on the instances.
#[test]
fn cpu_twin_hits_match_at_every_stamped_level() {
    let mut b = WorldBuilder::new();
    let patch = b.euclidean_room(3, 3, 0.0, 12.0, mat::CONCRETE, mat::CONCRETE, mat::SKY, true, 0);
    let world = b.finish(LevelMeta::default());
    let cell = patch.at(1, 1);
    let placements =
        [MeshPlacement { mesh_id: "tree", pose: Pose::new(cell, 0.5, 0.5, 0.4), scale: 0.12, ..Default::default() }];
    let (mut reg, _) = tree_registry(KitProfile::Quick);
    let on = reg.build_gpu_frame(&world, &placements);
    reg.set_ordered_bvh("tree", Some(false)).unwrap();
    let off = reg.build_gpu_frame(&world, &placements);
    assert!(on.instances.iter().all(|i| i.meta[2] & INST_FLAG_CLIPPED_BVH != 0));
    assert!(off.instances.iter().all(|i| i.meta[2] & INST_FLAG_ORDERED_BVH == 0));
    let alpha = alpha_of(&reg);
    let mut rng = Rng::new(0x161_5EED);
    for level in [0u32, 1, 2, 4] {
        let stamp = |f: &manifold_assets::MeshGpuFrame| {
            let mut f = f.clone();
            for inst in &mut f.instances {
                inst.meta[2] |= level << INST_CUTOUT_LEVEL_SHIFT;
            }
            f
        };
        let (on, off) = (stamp(&on), stamp(&off));
        let mut hits = 0;
        for _ in 0..2_000 {
            let o = [rng.f32(), rng.f32(), rng.f32() * 1.2];
            let to = [0.3 + rng.f32() * 0.4, 0.3 + rng.f32() * 0.4, 0.2 + rng.f32() * 0.8];
            let d = [to[0] - o[0], to[1] - o[1], to[2] - o[2]];
            for kind in [RayKind::Primary, RayKind::Shadow] {
                let a = cpu_ray_mesh_in_cell_cutout(&on, &alpha, cell, o, d, 10.0, kind);
                let b = cpu_ray_mesh_in_cell_cutout(&off, &alpha, cell, o, d, 10.0, kind);
                assert_eq!(a.map(|h| h.t.to_bits()), b.map(|h| h.t.to_bits()), "level {level}");
                hits += usize::from(a.is_some());
            }
        }
        assert!(hits > 200, "level {level}: {hits} hits");
    }
}

/// Copies never take the pool's nodes past the byte size of its triangle budget: a small budget
/// gets the eight ordered copies only, a smaller one none.
#[test]
fn pool_copies_stay_within_the_node_budget() {
    let mut b = WorldBuilder::new();
    let patch = b.euclidean_room(3, 3, 0.0, 12.0, mat::CONCRETE, mat::CONCRETE, mat::SKY, true, 0);
    let world = b.finish(LevelMeta::default());
    let placements = [MeshPlacement {
        mesh_id: "tree",
        pose: Pose::new(patch.at(1, 1), 0.5, 0.5, 0.0),
        scale: 0.12,
        ..Default::default()
    }];
    let (_, rest) = tree_registry(KitProfile::Quick);
    let (n_rest, n_clipped) = (rest.nodes.len(), clip_and_order_bvh(&rest).unwrap().nodes.len());
    let tris = rest.tris.len();
    // Budgets (in triangles) for which all sixteen copies fit, only eight, and none.
    let roomy = (n_rest * 16).max(n_clipped).div_ceil(3).max(tris);
    let eight = (n_rest * 8).div_ceil(3).max(tris);
    assert!(eight < roomy && pool_node_budget(eight) < n_clipped, "budgets are distinct");
    for (budget, flags, nodes) in [
        (roomy, INST_FLAG_ORDERED_BVH | INST_FLAG_CLIPPED_BVH, n_clipped),
        (eight, INST_FLAG_ORDERED_BVH, n_rest * 8),
        (tris, 0, n_rest),
    ] {
        let (mut reg, _) = tree_registry(KitProfile::Quick);
        reg.set_mesh_pool_budget(budget);
        let frame = reg.build_gpu_frame(&world, &placements);
        let inst = frame.instances.first().expect("the tree is placed");
        assert_eq!(inst.meta[2] & (INST_FLAG_ORDERED_BVH | INST_FLAG_CLIPPED_BVH), flags, "budget {budget}");
        assert_eq!(inst.meta[1] as usize, nodes, "budget {budget}");
        assert!(frame.node_count() <= pool_node_budget(budget).max(n_rest), "budget {budget}");
    }
}
