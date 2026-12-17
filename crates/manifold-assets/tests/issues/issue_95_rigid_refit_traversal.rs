//! Issue 95: node-animated (rigid) meshes are refit against a per-clip topology instead of being
//! rebuilt with the SAH for every pose. A refit keeps the tree of an older pose, so swinging limbs
//! can make rays visit more nodes than a fresh build of the same pose would. This measures that
//! cost on the Starter Content's articulated figures, through the frame builder itself: every
//! frame's BVH is traced by the same stackless walk the GPU runs (closest hit, `miss_skip` ropes)
//! and compared with the SAH build of the same triangles.
//!
//! `cargo test -p manifold-assets --release --test issues -- --nocapture issue_95_rigid_refit_traversal::`
//! prints the table.

use std::path::Path;

use manifold_assets::{
    AnimChannel, AnimationClip, AssetRegistry, BVH_SENTINEL, ChannelValues, CoordSpace, GpuBvhNode, GpuMeshTri,
    MeshAsset, MeshGpuFrame, MeshNode, PartBuilder, TOPOLOGY_MAX_AGE_BUILDS, build_bvh, load_gltf_path,
    starter::MeshPlacement,
};
use manifold_core::WorldBuilder;
use manifold_core::world::{LevelMeta, Pose, World};

/// Articulated Starter Content figures, all moved by their nodes (no skins).
const FIGURES: [&str; 4] = ["npc_guard", "npc_knight", "creature_hound", "mech_walker"];

fn starter_mesh(id: &str) -> MeshAsset {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("../../assets/meshes/{id}.glb"));
    load_gltf_path(id, &path, 1.0).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// A figure of `limbs` boxes of `segments^2 * 12` triangles each, every one on its own node,
/// swinging about the body by up to `swing` radians (clip 0, 2 s) or flying out to twelve times its
/// distance (clip 1, 2 s): wider motion than the Starter Content's figures.
fn swinging_figure(id: &str, limbs: usize, segments: usize, swing: f32) -> MeshAsset {
    let q_id = [0.0, 0.0, 0.0, 1.0];
    let mut nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], q_id, [1.0; 3])];
    let mut parts = Vec::new();
    let mut walk = Vec::new();
    let mut burst = Vec::new();
    for l in 0..limbs {
        let a = l as f32 / limbs as f32 * std::f32::consts::TAU;
        let home = [0.3 * a.cos(), 0.3 * a.sin(), 0.2 + 0.1 * l as f32];
        nodes.push(MeshNode::from_trs(format!("limb{l}"), Some(0), home, q_id, [1.0; 3]));
        let mut pb = PartBuilder::new(l + 1);
        let step = 0.2 / segments as f32;
        for i in 0..segments {
            for j in 0..segments {
                let lo = [-0.1 + i as f32 * step, -0.1 + j as f32 * step, 0.0];
                pb.add_box(lo, [lo[0] + step, lo[1] + step, 0.3], [0.8, 0.6, 0.5, 1.0], 0.6, 0.0);
            }
        }
        parts.push(pb.finish());
        let axis = if l % 2 == 0 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
        let fwd = manifold_assets::math::quat_from_axis_angle(axis, swing);
        let back = manifold_assets::math::quat_from_axis_angle(axis, -swing);
        walk.push(AnimChannel::linear(
            l + 1,
            vec![0.0, 0.5, 1.5, 2.0],
            ChannelValues::Rotation(vec![q_id, fwd, back, q_id]),
        ));
        let far = [home[0] * 12.0, home[1] * 12.0, home[2]];
        burst.push(AnimChannel::linear(l + 1, vec![0.0, 1.0, 2.0], ChannelValues::Translation(vec![home, far, home])));
    }
    MeshAsset::finish_full(
        id,
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        parts,
        vec![
            AnimationClip::named("swing", 2.0, walk),
            AnimationClip::named("burst", 2.0, burst),
        ],
        vec![],
        1.0,
    )
}

fn one_cell_world() -> World {
    let mut wb = WorldBuilder::new();
    wb.add_cell();
    wb.finish(LevelMeta::default())
}

/// Nodes and triangle tests of one ray's closest-hit walk.
#[derive(Clone, Copy, Default)]
struct Walk {
    nodes: u64,
    tris: u64,
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn hits_box(o: [f32; 3], inv: [f32; 3], lo: [f32; 3], hi: [f32; 3], t_max: f32) -> bool {
    let (mut t0, mut t1) = (0.0f32, t_max);
    for k in 0..3 {
        let (a, b) = ((lo[k] - o[k]) * inv[k], (hi[k] - o[k]) * inv[k]);
        t0 = t0.max(a.min(b));
        t1 = t1.min(a.max(b));
    }
    t0 <= t1
}

fn hit_tri(o: [f32; 3], d: [f32; 3], t: &GpuMeshTri) -> Option<f32> {
    let p = cross(d, t.e2);
    let det = dot(t.e1, p);
    if det.abs() < 1.0e-12 {
        return None;
    }
    let inv = 1.0 / det;
    let s = sub(o, t.v0);
    let u = dot(s, p) * inv;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = cross(s, t.e1);
    let v = dot(d, q) * inv;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let dist = dot(t.e2, q) * inv;
    (dist > 1.0e-6).then_some(dist)
}

/// The GPU's stackless walk over a BVH whose node and triangle indices start at `node_base` /
/// `tri_base`: a node whose box the ray meets (before the nearest hit so far) leads to the next
/// node, any other node (and a leaf, once tested) to its `miss_skip`.
fn walk(nodes: &[GpuBvhNode], tris: &[GpuMeshTri], node_base: u32, tri_base: u32, o: [f32; 3], d: [f32; 3]) -> Walk {
    let inv = d.map(|c| if c.abs() < 1.0e-12 { 1.0e12_f32.copysign(c) } else { 1.0 / c });
    let mut w = Walk::default();
    let mut best = f32::INFINITY;
    let mut i = 0usize;
    loop {
        let n = &nodes[i];
        w.nodes += 1;
        let count = (n.leaf_info >> 24) as usize;
        let next_on_miss = n.miss_skip;
        if hits_box(o, inv, n.aabb_min, n.aabb_max, best) {
            if count == 0 {
                i += 1;
                continue;
            }
            let first = (n.leaf_info & 0x00FF_FFFF) as usize - tri_base as usize;
            for t in &tris[first..first + count] {
                w.tris += 1;
                if let Some(dist) = hit_tri(o, d, t) {
                    best = best.min(dist);
                }
            }
        }
        if next_on_miss == BVH_SENTINEL {
            return w;
        }
        i = (next_on_miss - node_base) as usize;
    }
}

/// Rays at the posed figure from 14 directions (the 6 axes and the 8 diagonals), `grid` x `grid`
/// of them per direction across the figure's box.
fn rays(lo: [f32; 3], hi: [f32; 3], grid: usize) -> Vec<([f32; 3], [f32; 3])> {
    let c = [0, 1, 2].map(|k| 0.5 * (lo[k] + hi[k]));
    let r = 0.5 * dot(sub(hi, lo), sub(hi, lo)).sqrt() + 1.0e-3;
    let mut dirs: Vec<[f32; 3]> = Vec::new();
    for k in 0..3 {
        for s in [1.0f32, -1.0] {
            let mut d = [0.0; 3];
            d[k] = s;
            dirs.push(d);
        }
    }
    let q = 1.0 / 3.0f32.sqrt();
    for sx in [q, -q] {
        for sy in [q, -q] {
            for sz in [q, -q] {
                dirs.push([sx, sy, sz]);
            }
        }
    }
    let mut out = Vec::with_capacity(dirs.len() * grid * grid);
    for d in dirs {
        let helper = if d[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
        let u = cross(d, helper);
        let ul = dot(u, u).sqrt();
        let u = u.map(|x| x / ul);
        let v = cross(d, u);
        for a in 0..grid {
            for b in 0..grid {
                let fa = r * (2.0 * (a as f32 + 0.5) / grid as f32 - 1.0);
                let fb = r * (2.0 * (b as f32 + 0.5) / grid as f32 - 1.0);
                let o = [0, 1, 2].map(|k| c[k] - 2.0 * r * d[k] + fa * u[k] + fb * v[k]);
                out.push((o, d));
            }
        }
    }
    out
}

/// Node and triangle tests of all `rays` through the frame's single posed BVH, and through the SAH
/// build of the same triangles.
fn costs(frame: &MeshGpuFrame, posed: &[GpuMeshTri], rays: &[([f32; 3], [f32; 3])]) -> (Walk, Walk) {
    let (node_base, tri_base) = frame.dynamic_base();
    let fresh = build_bvh(posed);
    let (mut a, mut b) = (Walk::default(), Walk::default());
    for &(o, d) in rays {
        let w = walk(&frame.nodes, &frame.tris, node_base, tri_base, o, d);
        a.nodes += w.nodes;
        a.tris += w.tris;
        let w = walk(&fresh.nodes, &fresh.tris, 0, 0, o, d);
        b.nodes += w.nodes;
        b.tris += w.tris;
    }
    (a, b)
}

/// Traversal cost (node tests plus triangle tests) of the frame builder's BVHs relative to a SAH
/// build of each pose, per frame.
struct Ratios {
    mean: f64,
    worst: f64,
    worst_time: f32,
    rebuilds: usize,
}

fn measure(reg: &AssetRegistry, world: &World, mesh: &MeshAsset, clip: usize, dt: f32, builds: usize) -> Ratios {
    let mut sum = 0.0f64;
    let mut worst = (0.0f64, 0.0f32);
    let mut rebuilds = 0;
    for b in 0..builds {
        let t = b as f32 * dt;
        let placement = MeshPlacement {
            mesh_id: &mesh.id,
            pose: Pose::new(0, 0.5, 0.5, 0.0),
            scale: 0.5,
            anim_time: t,
            ..MeshPlacement::default()
        };
        let frame = reg.build_gpu_frame_with_clips(world, &[placement], &[clip]);
        let stats = reg.frame_build_stats();
        assert_eq!(stats.poses_refit + stats.poses_rebuilt, 1, "{} clip {clip} at {t}", mesh.id);
        rebuilds += stats.poses_rebuilt;
        let posed = mesh.posed_triangles(clip, t);
        let fresh = build_bvh(&posed);
        let (refit, sah) = costs(&frame, &posed, &rays(fresh.aabb_min, fresh.aabb_max, 12));
        let ratio = (refit.nodes + refit.tris) as f64 / (sah.nodes + sah.tris).max(1) as f64;
        sum += ratio;
        if ratio > worst.0 {
            worst = (ratio, t);
        }
    }
    Ratios { mean: sum / builds as f64, worst: worst.0, worst_time: worst.1, rebuilds }
}

#[test]
fn refit_figures_cost_little_more_to_trace_than_rebuilt_ones() {
    let world = one_cell_world();
    let builds = 2 * TOPOLOGY_MAX_AGE_BUILDS as usize;
    let mut all = Vec::new();
    let figures = FIGURES.iter().map(|id| starter_mesh(id)).chain([
        swinging_figure("six_limbs_swing_0.6", 6, 3, 0.6),
        swinging_figure("six_limbs_swing_1.5", 6, 3, 1.5),
    ]);
    for mesh in figures {
        let id = mesh.id.clone();
        assert!(mesh.is_animated() && !mesh.is_skinned(), "{id} is not node-animated");
        for clip in 0..mesh.animations.len().min(3) {
            // A fresh registry per run, so the first build of each run makes its topology.
            for (label, dt) in [("60 fps", 1.0 / 60.0f32), ("10 fps", 0.1)] {
                let mut reg = AssetRegistry::empty();
                reg.add_mesh(mesh.clone(), false).unwrap();
                let r = measure(&reg, &world, &mesh, clip, dt, builds);
                println!(
                    "issue 95 rigid refit traversal, {id} ({} tris) clip {clip} '{}', {label}: refit/SAH cost mean \
                     {:.3}x, worst {:.3}x (t = {:.2} s), {} SAH rebuilds in {builds} builds",
                    mesh.rest_bvh.tris.len(),
                    mesh.animations[clip].name,
                    r.mean,
                    r.worst,
                    r.worst_time,
                    r.rebuilds,
                );
                all.push((format!("{id} clip {clip} {label}"), r));
            }
        }
    }
    assert!(!all.is_empty());
    let mean = all.iter().map(|(_, r)| r.mean).sum::<f64>() / all.len() as f64;
    println!("issue 95 rigid refit traversal: mean over every run {mean:.3}x");
    for (what, r) in &all {
        assert!(r.mean <= MEAN_LIMIT, "{what}: refit BVHs cost {:.3}x a SAH build to trace on average", r.mean);
        assert!(r.worst <= WORST_LIMIT, "{what}: a refit BVH costs {:.3}x a SAH build to trace", r.worst);
    }
}

/// Bounds on the measured cost. Measured when written: every run's mean within 0.93-1.03x, the
/// worst single frame 1.40x (the 1.5 rad swing, just before its topology's refresh).
const MEAN_LIMIT: f64 = 1.15;
const WORST_LIMIT: f64 = 1.75;
