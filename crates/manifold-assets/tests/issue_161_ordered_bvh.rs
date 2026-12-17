//! Issue 161: direction-ordered mesh BVHs (`bvh_ordered`): every copy is the same tree, every
//! copy finds the same nearest hit, and the copy for the ray's octant visits fewer boxes.

use manifold_assets::bvh::{
    BVH_SENTINEL, BuiltBvh, GpuBvhNode, GpuMeshTri, MAX_LEAF_TRIS, build_bvh, tri_alpha_layers,
};
use manifold_assets::bvh_clip::{CLIPPED_BVH_COPIES, clip_and_order_bvh};
use manifold_assets::bvh_ordered::{BVH_ORDER_VARIANTS, ORDERED_BVH_MAX_NODES, order_bvh_by_octant, ray_octant};
use manifold_assets::realism_kit::{KitGroup, KitOptions, KitProfile, MemorySink, generate_into};
use manifold_assets::starter::{MeshManifestEntry, MeshPlacement};
use manifold_assets::{
    AssetRegistry, CoordSpace, INST_FLAG_CLIPPED_BVH, INST_FLAG_ORDERED_BVH, MeshAsset, MeshImportOptions, MeshNode,
    PartBuilder, cpu_ray_mesh_in_cell_layers, load_gltf_bytes_with_options,
};
use manifold_core::consts::mat;
use manifold_core::world::{LevelMeta, Pose};
use manifold_core::{Rng, WorldBuilder};
use std::sync::Arc;

/// Counters of one walk.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Walk {
    nodes: u32,
    tris: u32,
    /// Hits that passed the cut-out test and shortened the ray.
    accepted: u32,
    hit: Option<(u32, f32)>,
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
                w.accepted += 1;
                w.hit = Some((ti, t));
            }
        }
        node = n.miss_skip;
    }
    w
}

/// A quad soup: `n` random unit-ish quads in a box.
fn soup(rng: &mut Rng, n: usize) -> Vec<GpuMeshTri> {
    let mut tris = Vec::new();
    let z = bytemuck::Zeroable::zeroed;
    for _ in 0..n {
        let c = [rng.f32() * 4.0, rng.f32() * 4.0, rng.f32() * 4.0];
        let e1 = [rng.f32() - 0.5, rng.f32() - 0.5, rng.f32() - 0.5];
        let e2 = [rng.f32() - 0.5, rng.f32() - 0.5, rng.f32() - 0.5];
        tris.push(GpuMeshTri { v0: c, e1, e2, ..z() });
        tris.push(GpuMeshTri {
            v0: [c[0] + e1[0] + e2[0], c[1] + e1[1] + e2[1], c[2] + e1[2] + e2[2]],
            e1: e1.map(|v| -v),
            e2: e2.map(|v| -v),
            ..z()
        });
    }
    tris
}

/// Checks that nodes `[base, base + n)` are a threaded pre-order tree over exactly `leaves`.
fn assert_valid_tree(nodes: &[GpuBvhNode], base: usize, n: usize, leaves: &mut Vec<u32>) {
    fn visit(nodes: &[GpuBvhNode], i: usize, end: u32, leaves: &mut Vec<u32>) -> usize {
        let node = nodes[i];
        assert_eq!(node.miss_skip, end, "node {i} skips to the end of its subtree");
        if node.leaf_info >> 24 > 0 {
            leaves.push(node.leaf_info);
            return i + 1;
        }
        let first = i + 1;
        let second = nodes[first].miss_skip as usize;
        let after_first = visit(nodes, first, second as u32, leaves);
        assert_eq!(after_first, second, "the second child follows the first child's subtree");
        // A parent's box contains its children's.
        for c in [first, second] {
            for a in 0..3 {
                assert!(node.aabb_min[a] <= nodes[c].aabb_min[a] && node.aabb_max[a] >= nodes[c].aabb_max[a]);
            }
        }
        let after = visit(nodes, second, end, leaves);
        if end != BVH_SENTINEL {
            assert_eq!(after, end as usize);
        }
        after
    }
    assert_eq!(visit(nodes, base, BVH_SENTINEL, leaves), base + n);
}

#[test]
fn every_copy_is_the_same_tree() {
    let mut rng = Rng::new(0x161_0CDE);
    let plain = build_bvh(&soup(&mut rng, 300));
    let ordered = order_bvh_by_octant(&plain).expect("ordered");
    let n = plain.nodes.len();
    assert_eq!(ordered.nodes.len(), n * BVH_ORDER_VARIANTS as usize);
    assert!(ordered.tris == plain.tris && ordered.order == plain.order, "triangles are shared, not reordered");
    assert_eq!((ordered.aabb_min, ordered.aabb_max), (plain.aabb_min, plain.aabb_max));

    let mut want = Vec::new();
    assert_valid_tree(&plain.nodes, 0, n, &mut want);
    want.sort_unstable();
    for v in 0..BVH_ORDER_VARIANTS as usize {
        let mut leaves = Vec::new();
        assert_valid_tree(&ordered.nodes, v * n, n, &mut leaves);
        leaves.sort_unstable();
        assert_eq!(leaves, want, "copy {v} holds the same leaves");
        // Copy v's root box is the mesh's.
        assert_eq!(ordered.nodes[v * n].aabb_min, plain.nodes[0].aabb_min);
    }
    // Copies differ (the order really depends on the octant), and opposite octants mirror each
    // other at the root: what one visits first the other visits second.
    assert!(ordered.nodes[..n] != ordered.nodes[7 * n..]);
    let first_child = |v: usize| ordered.nodes[v * n + 1].aabb_min;
    let second_child = |v: usize| ordered.nodes[ordered.nodes[v * n + 1].miss_skip as usize].aabb_min;
    assert_eq!(first_child(0), second_child(7));
    assert_eq!(second_child(0), first_child(7));

    // Not ordered: empty, a single leaf, and trees past the size cap.
    assert!(order_bvh_by_octant(&BuiltBvh::empty()).is_none());
    assert!(order_bvh_by_octant(&build_bvh(&soup(&mut rng, 1))).is_none());
    let big = build_bvh(&soup(&mut rng, ORDERED_BVH_MAX_NODES));
    assert!(big.nodes.len() > ORDERED_BVH_MAX_NODES);
    assert!(order_bvh_by_octant(&big).is_none());
}

#[test]
fn every_copy_finds_the_same_nearest_hit() {
    let mut rng = Rng::new(0x161_0A11);
    let plain = build_bvh(&soup(&mut rng, 400));
    let ordered = order_bvh_by_octant(&plain).unwrap();
    let n = plain.nodes.len() as u32;
    let opaque = |_: &GpuMeshTri, _: f32, _: f32| false;
    let (mut hits, mut own, mut fixed) = (0u32, 0u64, 0u64);
    for _ in 0..4_000 {
        let o = [rng.f32() * 12.0 - 4.0, rng.f32() * 12.0 - 4.0, rng.f32() * 12.0 - 4.0];
        let to = [rng.f32() * 4.0, rng.f32() * 4.0, rng.f32() * 4.0];
        let d = [to[0] - o[0], to[1] - o[1], to[2] - o[2]];
        let reference = walk(&plain.nodes, &plain.tris, 0, o, d, &opaque);
        for v in 0..BVH_ORDER_VARIANTS {
            let got = walk(&ordered.nodes, &ordered.tris, v * n, o, d, &opaque);
            assert_eq!(got.hit.map(|h| h.1), reference.hit.map(|h| h.1), "copy {v} finds the same distance");
        }
        hits += u32::from(reference.hit.is_some());
        own += u64::from(walk(&ordered.nodes, &ordered.tris, ray_octant(d) * n, o, d, &opaque).nodes);
        fixed += u64::from(reference.nodes);
    }
    assert!(hits > 1_000, "{hits} of 4000 rays hit");
    assert!(own < fixed, "the octant's copy visits fewer nodes in total: {own} vs {fixed}");
}

fn kit_tree() -> MeshAsset {
    let mut sink = MemorySink::default();
    let opts = KitOptions { seed: 1, profile: KitProfile::Quick, groups: vec![KitGroup::Trees] };
    let manifest = generate_into(&opts, &mut sink).expect("generate trees");
    let entry = manifest.meshes.iter().find(|m| m.name == "kit_tree_00").unwrap();
    let import = MeshImportOptions::real_scale().keep_origin().with_texture_size(1024);
    load_gltf_bytes_with_options("tree", sink.files.get(&entry.file).unwrap(), &import).unwrap()
}

/// Six opaque slats in a row (no cut-out triangles).
fn opaque_box(id: &str) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    for k in 0..6 {
        let x = k as f32 * 0.1;
        pb.add_box([x, -0.2, 0.0], [x + 0.05, 0.2, 0.5], [0.6, 0.4, 0.3, 1.0], 0.7, 0.0);
    }
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish_full(id, "test", id, CoordSpace::ManifoldZUp, nodes, vec![pb.finish()], vec![], vec![], 0.5)
}

/// The registry orders the BVH of a mesh with cut-out triangles when it enters the static pool,
/// flags its instances, and every ray still finds what it found before.
#[test]
fn registry_orders_cutout_meshes_and_flags_their_instances() {
    let mut b = WorldBuilder::new();
    let patch = b.euclidean_room(3, 3, 0.0, 12.0, mat::CONCRETE, mat::CONCRETE, mat::SKY, true, 0);
    let world = b.finish(LevelMeta::default());
    let cell = patch.at(1, 1);
    let mut reg = AssetRegistry::empty();
    let tree = reg.add_mesh(kit_tree(), false).unwrap() as u32;
    let crate_ = reg.add_mesh(opaque_box("crate"), false).unwrap() as u32;
    let placements = [
        MeshPlacement { mesh_id: "tree", pose: Pose::new(cell, 0.5, 0.5, 0.4), scale: 0.12, ..Default::default() },
        MeshPlacement { mesh_id: "crate", pose: Pose::new(cell, 0.2, 0.8, 0.0), ..Default::default() },
    ];
    let rest_nodes = |reg: &AssetRegistry, id: &str| reg.mesh(id).unwrap().rest_bvh_ref().unwrap().nodes.len() as u32;
    let (tree_nodes, crate_nodes) = (rest_nodes(&reg, "tree"), rest_nodes(&reg, "crate"));
    // The tree's cards have transparent margins: its copies are clipped (`bvh_clip`), sixteen of a
    // tree rebuilt over the clipped boxes.
    let clipped_nodes =
        clip_and_order_bvh(reg.mesh("tree").unwrap().rest_bvh_ref().unwrap()).expect("clipped").nodes.len() as u32;
    assert_eq!(clipped_nodes % CLIPPED_BVH_COPIES, 0);

    let ordered = reg.build_gpu_frame(&world, &placements);
    for inst in &ordered.instances {
        if inst.meta[0] == tree {
            assert_ne!(inst.meta[2] & INST_FLAG_ORDERED_BVH, 0, "a cut-out mesh is ordered");
            assert_ne!(inst.meta[2] & INST_FLAG_CLIPPED_BVH, 0, "and clipped");
            assert_eq!(inst.meta[1], clipped_nodes);
        } else {
            assert_eq!(inst.meta[0], crate_);
            assert_eq!(inst.meta[2] & (INST_FLAG_ORDERED_BVH | INST_FLAG_CLIPPED_BVH), 0, "an opaque mesh is not");
            assert_eq!(inst.meta[1], crate_nodes);
        }
    }
    assert!(ordered.instances.iter().any(|i| i.meta[0] == tree));
    // The frame still fits its own size exactly (the eight copies name each triangle once).
    let mut fitted = ordered.clone();
    assert_eq!(fitted.truncate_to_fit(ordered.node_count(), ordered.tri_count(), ordered.instances.len()), 0);
    assert!(ordered.limit_warnings().is_empty());

    // The same frame with ordering forced off: same triangles, an eighth of the tree's nodes.
    reg.set_ordered_bvh("tree", Some(false)).unwrap();
    let plain = reg.build_gpu_frame(&world, &placements);
    assert!(plain.instances.iter().all(|i| i.meta[2] & INST_FLAG_ORDERED_BVH == 0));
    assert_eq!(plain.instances.iter().find(|i| i.meta[0] == tree).unwrap().meta[1], tree_nodes);

    // Rays from every octant find the same thing in both frames.
    let std_layers: &[Arc<[u8]>] = &reg.mesh_textures;
    let large: &[Arc<[u8]>] = &reg.large_mesh_textures;
    let mut rng = Rng::new(0x161_F4A3);
    let mut hits = 0;
    for _ in 0..3_000 {
        let o = [rng.f32(), rng.f32(), rng.f32() * 1.2];
        let to = [0.3 + rng.f32() * 0.4, 0.3 + rng.f32() * 0.4, 0.2 + rng.f32() * 0.8];
        let d = [to[0] - o[0], to[1] - o[1], to[2] - o[2]];
        let a = cpu_ray_mesh_in_cell_layers(&ordered, std_layers, large, cell, o, d, 10.0);
        let b = cpu_ray_mesh_in_cell_layers(&plain, std_layers, large, cell, o, d, 10.0);
        assert_eq!(a.map(|h| (h.t.to_bits(), h.albedo)), b.map(|h| (h.t.to_bits(), h.albedo)));
        hits += usize::from(a.is_some());
    }
    assert!(hits > 500, "{hits} of 3000 rays hit");

    // Back to the default, and forcing an opaque mesh on.
    reg.set_ordered_bvh("tree", None).unwrap();
    reg.set_ordered_bvh("crate", Some(true)).unwrap();
    let frame = reg.build_gpu_frame(&world, &placements);
    assert!(frame.instances.iter().all(|i| i.meta[2] & INST_FLAG_ORDERED_BVH != 0));
    // Nothing of the opaque mesh is transparent: eight ordered copies, no clipped ones.
    let crate_inst = frame.instances.iter().find(|i| i.meta[0] == crate_).unwrap();
    assert_eq!(crate_inst.meta[2] & INST_FLAG_CLIPPED_BVH, 0);
    assert_eq!(crate_inst.meta[1], crate_nodes * BVH_ORDER_VARIANTS);
    assert!(reg.set_ordered_bvh("nope", Some(true)).is_err());

    // The manifest key.
    let entry: MeshManifestEntry = toml::from_str("id = \"tree\"\nordered_bvh = false\n").unwrap();
    assert_eq!(entry.ordered_bvh, Some(false));
    let unset = toml::to_string(&MeshManifestEntry { id: "tree".into(), ..Default::default() }).unwrap();
    assert!(!unset.contains("ordered_bvh"));
}

/// `ordered_bvh = true` in `assets.toml` orders an opaque mesh when the folder is loaded; a mesh
/// without the key keeps the default (opaque: not ordered).
#[test]
fn manifest_key_orders_a_mesh_on_load() {
    let dir = std::env::temp_dir().join(format!("manifold_issue_161_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("meshes")).unwrap();
    for id in ["slats_a", "slats_b"] {
        std::fs::write(dir.join(format!("meshes/{id}.glb")), opaque_box(id).export_glb_bytes()).unwrap();
    }
    std::fs::write(dir.join("assets.toml"), "[[meshes]]\nid = \"slats_a\"\ntarget_height = 0.5\nordered_bvh = true\n")
        .unwrap();
    let reg = AssetRegistry::load_from_dir(&dir);
    let _ = std::fs::remove_dir_all(&dir);
    assert!(!reg.warnings.iter().any(|w| w.contains("slats_a")), "{:?}", reg.warnings);

    let mut b = WorldBuilder::new();
    let patch = b.euclidean_room(3, 3, 0.0, 12.0, mat::CONCRETE, mat::CONCRETE, mat::SKY, true, 0);
    let world = b.finish(LevelMeta::default());
    let cell = patch.at(1, 1);
    let placements = [
        MeshPlacement { mesh_id: "slats_a", pose: Pose::new(cell, 0.3, 0.3, 0.0), ..Default::default() },
        MeshPlacement { mesh_id: "slats_b", pose: Pose::new(cell, 0.7, 0.7, 0.0), ..Default::default() },
    ];
    let a = reg.mesh_handle("slats_a").unwrap().index() as u32;
    let frame = reg.build_gpu_frame(&world, &placements);
    assert!(frame.instances.iter().any(|i| i.meta[0] == a) && frame.instances.iter().any(|i| i.meta[0] != a));
    for inst in &frame.instances {
        assert_eq!(inst.meta[2] & INST_FLAG_ORDERED_BVH != 0, inst.meta[0] == a, "mesh {}", inst.meta[0]);
    }
}

/// The case of the issue: rays through a tree crown of alpha cards, with the real leaf texture.
#[test]
fn crown_rays_visit_fewer_boxes() {
    let mut sink = MemorySink::default();
    let profile = if std::env::var_os("ISSUE_161_FULL").is_some() { KitProfile::Full } else { KitProfile::Quick };
    let opts = KitOptions { seed: 1, profile, groups: vec![KitGroup::Trees] };
    let manifest = generate_into(&opts, &mut sink).expect("generate trees");
    let entry = manifest.meshes.iter().find(|m| m.name == "kit_tree_00").unwrap();
    let import = MeshImportOptions::real_scale().keep_origin().with_texture_size(1024);
    let mesh = load_gltf_bytes_with_options("kit_tree_00", sink.files.get(&entry.file).unwrap(), &import).unwrap();
    let mut reg = AssetRegistry::empty();
    reg.add_mesh(mesh, false).unwrap();
    let mesh = reg.mesh("kit_tree_00").unwrap();
    let plain = mesh.rest_bvh_ref().expect("a static mesh").clone();
    let ordered = order_bvh_by_octant(&plain).expect("ordered");
    let n = plain.nodes.len() as u32;
    let std_layers: &[Arc<[u8]>] = &reg.mesh_textures;
    let large: &[Arc<[u8]>] = &reg.large_mesh_textures;
    let cut_out = |tri: &GpuMeshTri, u: f32, v: f32| {
        let cutoff = tri.alpha_cutoff();
        cutoff > 0.0 && tri_alpha_layers(tri, std_layers, large, u, v) < cutoff
    };
    assert!(plain.tris.iter().any(|t| t.alpha_cutoff() > 0.0), "the crown is alpha cards");

    // Rays from all around the crown through points inside it.
    let (lo, hi) = (plain.aabb_min, plain.aabb_max);
    let radius = (0..3).map(|a| hi[a] - lo[a]).fold(0.0f32, f32::max);
    let crown_lo_z = lo[2] + 0.45 * (hi[2] - lo[2]);
    let mut rng = Rng::new(0x161_7EE5);
    let (mut fixed, mut own) = (Walk::default(), Walk::default());
    let (mut fixed_hit_nodes, mut own_hit_nodes) = (0u64, 0u64);
    let mut hits = 0u32;
    let rays = 6_000;
    for _ in 0..rays {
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
        let o = [0, 1, 2].map(|a| target[a] - dir[a] * radius * 1.5);
        let a = walk(&plain.nodes, &plain.tris, 0, o, dir, &cut_out);
        let b = walk(&ordered.nodes, &ordered.tris, ray_octant(dir) * n, o, dir, &cut_out);
        assert_eq!(a.hit.map(|h| h.1), b.hit.map(|h| h.1), "same nearest leaf texel");
        hits += u32::from(a.hit.is_some());
        if a.hit.is_some() {
            fixed_hit_nodes += u64::from(a.nodes + a.tris);
            own_hit_nodes += u64::from(b.nodes + b.tris);
        }
        fixed.nodes += a.nodes;
        fixed.tris += a.tris;
        fixed.accepted += a.accepted;
        own.nodes += b.nodes;
        own.tris += b.tris;
        own.accepted += b.accepted;
    }
    let per = |x: u32| x as f64 / rays as f64;
    println!(
        "issue 161 crown rays ({} tris, {n} nodes, {hits}/{rays} hit): fixed order {:.1} nodes, {:.1} tris, {:.2} accepted \
         hits per ray; ordered {:.1} nodes, {:.1} tris, {:.2} accepted hits per ray",
        plain.tris.len(),
        per(fixed.nodes),
        per(fixed.tris),
        per(fixed.accepted),
        per(own.nodes),
        per(own.tris),
        per(own.accepted)
    );
    println!(
        "issue 161 rays that hit: {:.1} box and triangle tests per ray in fixed order, {:.1} ordered",
        fixed_hit_nodes as f64 / hits as f64,
        own_hit_nodes as f64 / hits as f64
    );
    assert!(hits > rays / 4);
    // The small test tree gains about 9 % of box tests and 13 % of triangle tests; the kit's
    // full-size trees (run with ISSUE_161_FULL=1) about a third and 40 %.
    assert!(
        (own.nodes as f64) < fixed.nodes as f64 * 0.95 && (own.tris as f64) < fixed.tris as f64 * 0.92,
        "ordered walk: {} nodes / {} tris, fixed: {} / {}",
        own.nodes,
        own.tris,
        fixed.nodes,
        fixed.tris
    );
}
