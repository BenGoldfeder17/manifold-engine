//! Issue 71: a flat mesh lying on the floor (a 2-cell kerb) is copied only into the cells its
//! posed box overlaps, not into every cell its footprint radius reaches; the copies left out can
//! never be hit by a ray inside that cell. Tilts below 1e-4 rad count as upright.

use bytemuck::bytes_of;
use manifold_assets::{
    AssetRegistry, BuiltBvh, CoordSpace, GpuMeshInst, INST_FLAG_MIRRORED, INST_FLAG_PORTAL_DUP, MESH_TILT_EPSILON,
    MeshAsset, MeshGpuFrame, MeshImportOptions, MeshNode, MeshTilt, PartBuilder, append_bvh_to_frame,
    cpu_ray_mesh_in_cell, footprint_radius_tilted, instance_unfold_limits, make_gpu_mesh_inst_tilted, mesh_axes,
    place_bvh_instance_in_world_tilted, starter::MeshPlacement,
};
use manifold_core::consts::{CEIL, mat};
use manifold_core::topo::{pass_sight, unfold_all};
use manifold_core::world::{CellId, LevelMeta, Pose, World};
use manifold_core::{Rng, WorldBuilder};
use std::collections::BTreeSet;

/// An open `n` x `n` room and its cells, `cells[y][x]`.
fn grid(n: u32) -> (World, Vec<Vec<CellId>>) {
    let mut b = WorldBuilder::new();
    let room = b.euclidean_room(n, n, 0.0, CEIL, mat::WHITE_TILE, mat::PLASTER, mat::CEIL_TILE, true, 0);
    let cells = (0..n).map(|y| (0..n).map(|x| room.at(x, y)).collect()).collect();
    (b.finish(LevelMeta::default()), cells)
}

/// Grid coordinates of `cell`.
fn coords(cells: &[Vec<CellId>], cell: CellId) -> (i32, i32) {
    for (y, row) in cells.iter().enumerate() {
        if let Some(x) = row.iter().position(|&c| c == cell) {
            return (x as i32, y as i32);
        }
    }
    panic!("cell {cell} is not in the grid");
}

/// A kerb piece: 2 cells long (local x), 0.3 wide, 0.035 tall, lying on the floor.
fn registry() -> AssetRegistry {
    let mut pb = PartBuilder::new(0);
    pb.add_box([-1.0, -0.15, 0.0], [1.0, 0.15, 0.035], [0.9, 0.9, 0.9, 1.0], 0.7, 0.0);
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    let kerb = MeshAsset::finish_full_with_options(
        "test_kerb",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        vec![],
        vec![],
        MeshImportOptions::scale(1.0),
    );
    let mut reg = AssetRegistry::builtin_starter();
    reg.add_mesh(kerb, false).unwrap();
    reg
}

fn kerb_bvh(reg: &AssetRegistry) -> &BuiltBvh {
    let bvh = &reg.mesh("test_kerb").unwrap().rest_bvh;
    let close = |a: [f32; 3], b: [f32; 3]| (0..3).all(|k| (a[k] - b[k]).abs() < 1e-4);
    assert!(
        close(bvh.aabb_min, [-1.0, -0.15, 0.0]) && close(bvh.aabb_max, [1.0, 0.15, 0.035]),
        "{:?} {:?}",
        bvh.aabb_min,
        bvh.aabb_max
    );
    bvh
}

/// Grid coordinates of the cells a frame's instances are in.
fn instance_cells(frame: &MeshGpuFrame, cells: &[Vec<CellId>]) -> BTreeSet<(i32, i32)> {
    frame.instances.iter().map(|i| coords(cells, i.cell)).collect()
}

/// Cells of the grid that the horizontal footprint of the box `lo..hi`, posed at grid point
/// `(px, py)` with `yaw`, covers: point sampling of the box, 0.005 cells apart.
fn sampled_cells(px: f32, py: f32, yaw: f32, lo: [f32; 3], hi: [f32; 3]) -> BTreeSet<(i32, i32)> {
    let (s, c) = yaw.sin_cos();
    let n = |a: f32, b: f32| ((b - a) / 0.005).ceil() as usize;
    let (nx, ny) = (n(lo[0], hi[0]), n(lo[1], hi[1]));
    let mut out = BTreeSet::new();
    for i in 0..=nx {
        let x = lo[0] + (hi[0] - lo[0]) * i as f32 / nx as f32;
        for j in 0..=ny {
            let y = lo[1] + (hi[1] - lo[1]) * j as f32 / ny as f32;
            let (wx, wy) = (px + x * c - y * s, py + x * s + y * c);
            out.insert((wx.floor() as i32, wy.floor() as i32));
        }
    }
    out
}

#[test]
fn flat_two_cell_piece_is_copied_only_where_it_lies() {
    let reg = registry();
    let (lo, hi) = {
        let b = kerb_bvh(&reg);
        (b.aabb_min, b.aabb_max)
    };
    let (world, cells) = grid(7);
    let at = |yaw: f32| {
        let p =
            MeshPlacement { mesh_id: "test_kerb", pose: Pose::new(cells[3][3], 0.5, 0.5, yaw), ..Default::default() };
        reg.build_gpu_frame(&world, &[p])
    };

    // Along +x at the centre of cell (3, 3): the piece covers x 2.5 .. 4.5, y 3.35 .. 3.65 of the
    // grid, so only the cell itself and its east and west neighbours, not the 3 x 3 block its
    // footprint radius (1.01 cells) reaches.
    let along = at(0.0);
    assert_eq!(along.instances.len(), 3, "{:?}", instance_cells(&along, &cells));
    assert_eq!(instance_cells(&along, &cells), BTreeSet::from([(2, 3), (3, 3), (4, 3)]));
    assert_eq!(coords(&cells, along.instances[0].cell), (3, 3), "the pivot cell's instance comes first");
    assert_eq!(along.instances[0].meta[2] & INST_FLAG_PORTAL_DUP, 0);

    // Turned, it gets exactly the cells its box overlaps, found by point sampling of the box:
    // at 45 degrees it lies across the diagonal (pivot, the four edge neighbours, north-east and
    // south-west); at 90 degrees along the column.
    for yaw in [std::f32::consts::FRAC_PI_4, std::f32::consts::FRAC_PI_2, 2.0] {
        let turned = at(yaw);
        let want = sampled_cells(3.5, 3.5, yaw, lo, hi);
        assert_eq!(instance_cells(&turned, &cells), want, "yaw {yaw}");
        assert_eq!(turned.instances.len(), want.len(), "one instance per cell, yaw {yaw}");
    }
    assert_eq!(
        sampled_cells(3.5, 3.5, std::f32::consts::FRAC_PI_4, lo, hi),
        BTreeSet::from([(2, 2), (2, 3), (3, 2), (3, 3), (3, 4), (4, 3), (4, 4)])
    );
}

#[test]
fn tiny_tilt_is_untilted() {
    let tiny = MeshTilt::new(1e-6, -1e-6);
    assert!(tiny.is_none());
    assert!(!MeshTilt::new(1e-3, 0.0).is_none());
    assert!(!MeshTilt::new(0.0, -1e-3).is_none());
    assert!(!MeshTilt::new(f32::NAN, 0.0).is_none(), "NaN is not upright");
    assert_eq!(MESH_TILT_EPSILON, 1.0e-4);
    assert!(MeshTilt::new(-0.99 * MESH_TILT_EPSILON, 0.99 * MESH_TILT_EPSILON).is_none());
    assert!(!MeshTilt::new(MESH_TILT_EPSILON, 0.0).is_none() && !MeshTilt::new(0.0, -MESH_TILT_EPSILON).is_none());

    // The instance, its footprint radius and the whole placement are bit-identical to the
    // untilted ones.
    let (lo, hi) = ([-1.0, -0.15, 0.0], [1.0, 0.15, 0.035]);
    for (yaw, mirrored) in [(0.0, false), (0.7, true), (-2.9, false)] {
        let inst =
            |tilt| make_gpu_mesh_inst_tilted(4, [0.3, 0.6, 0.1], yaw, tilt, 1.3, mirrored, 2, 7, 5, lo, hi, 3, 0);
        let (a, b) = (inst(tiny), inst(MeshTilt::NONE));
        assert_eq!(bytes_of(&a), bytes_of(&b), "yaw {yaw}");
    }
    assert_eq!(
        footprint_radius_tilted(lo, hi, 1.3, tiny).to_bits(),
        footprint_radius_tilted(lo, hi, 1.3, MeshTilt::NONE).to_bits()
    );
    let (world, cells) = grid(5);
    let mut rng = Rng::new(71);
    for _ in 0..50 {
        let mut pose = Pose::new(cells[2][2], rng.f32(), rng.f32(), rng.range_f32(-4.0, 4.0));
        pose.mirror = rng.chance(0.5);
        let place = |tilt| {
            let mut f = MeshGpuFrame::new();
            place_bvh_instance_in_world_tilted(&mut f, &world, 0, 3, 0, lo, hi, 0, pose, 0.0, 1.0, tilt, false);
            f
        };
        let (a, b) = (place(tiny), place(MeshTilt::NONE));
        assert_eq!(
            bytemuck::cast_slice::<GpuMeshInst, u8>(&a.instances),
            bytemuck::cast_slice::<GpuMeshInst, u8>(&b.instances)
        );
    }
}

/// The old rule's copy list, for a BVH at root 0 of the frame: every cell of the portal flood
/// whose square the footprint radius reaches (no box test at any depth, so a superset of what
/// the old rule kept beyond 2 steps), with each copy's position, yaw and mirror flag.
#[allow(clippy::type_complexity)]
fn radius_copies(
    world: &World,
    bvh: &BuiltBvh,
    pose: Pose,
    z_base: f32,
    scale: f32,
    tilt: MeshTilt,
) -> Vec<(GpuMeshInst, [f32; 3], f32, bool)> {
    let (lo, hi) = (bvh.aabb_min, bvh.aabb_max);
    let scale = scale.max(0.05);
    let floor_z = world.cell(pose.cell).floor.at(pose.x, pose.y) + z_base;
    let r = footprint_radius_tilted(lo, hi, scale, tilt);
    let (steps, cap) = instance_unfold_limits(pose.x, pose.y, r);
    let count = bvh.nodes.len() as u32;
    let mut out = Vec::new();
    for (idx, u) in unfold_all(world, pose.cell, steps, cap, pass_sight).iter().enumerate() {
        let to_u = u.to_root.inverse();
        let c = to_u.point([pose.x, pose.y]);
        if c[0] + r < 0.0 || c[0] - r > 1.0 || c[1] + r < 0.0 || c[1] - r > 1.0 {
            continue;
        }
        let (yaw, mirrored) = (to_u.yaw(pose.yaw), pose.mirror ^ to_u.mirror);
        let mut flags = if mirrored { INST_FLAG_MIRRORED } else { 0 };
        if idx > 0 {
            flags |= INST_FLAG_PORTAL_DUP;
        }
        let pos = [c[0], c[1], floor_z + to_u.dz];
        out.push((
            make_gpu_mesh_inst_tilted(u.cell, pos, yaw, tilt, scale, mirrored, 0, count, 0, lo, hi, 0, flags),
            pos,
            yaw,
            mirrored,
        ));
    }
    out
}

/// Distance along `d` from `o` (inside the unit square) to the square's edge.
fn to_cell_exit(o: [f32; 3], d: [f32; 3]) -> f32 {
    let mut t = f32::INFINITY;
    for k in 0..2 {
        if d[k] > 1e-6 {
            t = t.min((1.0 - o[k]) / d[k]);
        } else if d[k] < -1e-6 {
            t = t.min(-o[k] / d[k]);
        }
    }
    t.min(4.0)
}

fn normalize(v: [f32; 3]) -> [f32; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    v.map(|c| c / l)
}

#[test]
fn copies_never_lose_a_hit() {
    let reg = registry();
    let bvh = kerb_bvh(&reg).clone();
    let (world, cells) = grid(7);
    let mut base = MeshGpuFrame::new();
    let (root, count) = append_bvh_to_frame(&mut base, &bvh);
    assert_eq!((root, count as usize), (0, bvh.nodes.len()));
    let mut rng = Rng::new(0x71);
    let (mut rays, mut hits, mut trimmed, mut tested_cells, mut toward_left_out) =
        (0usize, 0usize, 0usize, 0usize, 0usize);
    for i in 0..200 {
        let mut pose =
            Pose::new(cells[3][3], rng.f32(), rng.f32(), rng.range_f32(-std::f32::consts::PI, std::f32::consts::PI));
        pose.mirror = rng.chance(0.3);
        let scale = rng.range_f32(0.5, 1.6);
        // A quarter of the poses tilted (the box test is conservative for them).
        let tilt =
            if i % 4 == 3 { MeshTilt::new(rng.range_f32(-0.6, 0.6), rng.range_f32(-0.6, 0.6)) } else { MeshTilt::NONE };
        let z_base = rng.range_f32(0.0, 0.1);

        let mut new = base.clone();
        place_bvh_instance_in_world_tilted(
            &mut new,
            &world,
            root,
            count,
            0,
            bvh.aabb_min,
            bvh.aabb_max,
            0,
            pose,
            z_base,
            scale,
            tilt,
            false,
        );
        let old_list = radius_copies(&world, &bvh, pose, z_base, scale, tilt);
        let mut old = base.clone();
        old.instances = old_list.iter().map(|c| c.0).collect();

        // The new list is the old one minus some copies, in the same order.
        let mut rest = old.instances.iter();
        for n in &new.instances {
            assert!(rest.any(|o| bytes_of(o) == bytes_of(n)), "pose {i}: an instance the old rule did not make");
        }
        assert_eq!(new.instances.first().map(|i| i.cell), Some(pose.cell), "pose {i}: the pivot copy is kept");
        trimmed += old.instances.len() - new.instances.len();

        // In every cell the old rule copied into, rays inside the cell hit the same thing.
        for &(inst, pos, yaw, mirrored) in &old_list {
            tested_cells += 1;
            let left_out = new.instances.iter().all(|n| n.cell != inst.cell);
            let axes = mesh_axes(yaw, tilt, mirrored);
            for k in 0..50 {
                let o = [rng.f32(), rng.f32(), rng.range_f32(0.0, 0.3)];
                let d = if k % 2 == 0 {
                    // Aimed at a random point of the piece's box, wherever it lies.
                    let l = [0, 1, 2].map(|a| rng.range_f32(bvh.aabb_min[a], bvh.aabb_max[a]));
                    let p =
                        [0, 1, 2].map(|a| pos[a] + scale * (l[0] * axes[0][a] + l[1] * axes[1][a] + l[2] * axes[2][a]));
                    normalize([p[0] - o[0], p[1] - o[1], p[2] - o[2]])
                } else {
                    normalize([rng.range_f32(-1.0, 1.0), rng.range_f32(-1.0, 1.0), rng.range_f32(-1.0, 0.2)])
                };
                let t_max = to_cell_exit(o, d);
                let a = cpu_ray_mesh_in_cell(&new, inst.cell, o, d, t_max).map(|h| h.t.to_bits());
                let b = cpu_ray_mesh_in_cell(&old, inst.cell, o, d, t_max).map(|h| h.t.to_bits());
                assert_eq!(a, b, "pose {i}, cell {:?}, ray {k}: {o:?} {d:?}", coords(&cells, inst.cell));
                rays += 1;
                hits += b.is_some() as usize;
                // Rays from a cell whose copy was left out that would reach the piece if they
                // went on past the cell's edge.
                toward_left_out += (left_out && cpu_ray_mesh_in_cell(&old, inst.cell, o, d, 10.0).is_some()) as usize;
            }
        }
    }
    eprintln!(
        "{rays} rays in {tested_cells} cells, {hits} hits; {trimmed} copies left out, {toward_left_out} rays aimed past them"
    );
    assert!(trimmed >= 400, "too few copies left out to test ({trimmed})");
    assert!(hits >= 2000, "too few rays hit the piece ({hits})");
    assert!(toward_left_out >= 1000, "too few rays towards a left-out copy ({toward_left_out})");
}
