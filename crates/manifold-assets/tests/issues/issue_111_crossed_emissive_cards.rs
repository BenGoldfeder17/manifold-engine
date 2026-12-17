//! Issue #111: crossed double-sided emissive cards (flames, torches) were dropped from area-light
//! extraction at random, because the hollow-enclosure test read the sign of a sum that is
//! rounding noise for cards passing through the emitter's centroid.

use manifold_assets::starter::MeshPlacement;
use manifold_assets::{
    AssetRegistry, CoordSpace, EmissiveLightShape, MeshAsset, MeshGpuFrame, MeshImportOptions, MeshMaterial, MeshNode,
    MeshOrigin, NO_MESH_TEX, PartBuilder,
};
use manifold_core::Rng;
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::world::{GeometryMode, LevelMeta, Pose, SkySettings, World};

fn test_world() -> World {
    let mut wb = WorldBuilder::new();
    wb.euclidean_room(1, 1, 0.0, 2.5, mat::PLASTER, mat::PLASTER, mat::CEIL_TILE, false, 0);
    wb.finish(LevelMeta {
        geometry_mode: GeometryMode::Euclidean,
        sky: SkySettings { enabled: false, ..SkySettings::default() },
        ..LevelMeta::default()
    })
}

fn finish_mesh(id: &str, pb: PartBuilder, double_sided: bool) -> MeshAsset {
    let mut part = pb.finish();
    part.surface.material = 1;
    let mat = MeshMaterial {
        name: "flame".into(),
        emissive: [3.0, 1.6, 0.4],
        roughness: 0.9,
        double_sided,
        ..MeshMaterial::default()
    };
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish_full_with_options(
        id,
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![part],
        Vec::new(),
        Vec::new(),
        MeshImportOptions { origin: MeshOrigin::Authored, ..MeshImportOptions::scale(1.0) },
    )
    .with_materials(vec![mat])
}

/// `cards` vertical quads through the z axis, `yaw` apart from a start angle, each 0.3 wide and
/// 0.5 tall, with every vertex moved by up to `jitter` cells. With `back_faces` each card is
/// authored as two single-sided quads back to back (the reporter's workaround) instead of one
/// double-sided quad.
fn crossed_cards(id: &str, cards: usize, yaw: f32, jitter: f32, rng: &mut Rng, back_faces: bool) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.set_texture(NO_MESH_TEX);
    pb.set_metallic(0.0);
    for k in 0..cards {
        let a = yaw + std::f32::consts::PI * k as f32 / cards as f32;
        let (s, c) = a.sin_cos();
        let mut j = || if jitter > 0.0 { rng.range_f32(-jitter, jitter) } else { 0.0 };
        let mut corner = |along: f32, z: f32| [c * along + j(), s * along + j(), z + j()];
        let quad = [corner(-0.15, 0.0), corner(0.15, 0.0), corner(0.15, 0.5), corner(-0.15, 0.5)];
        let n = [s, -c, 0.0];
        pb.add_quad(quad, n, [1.0, 1.0, 1.0, 1.0], 0.9, 0.0);
        if back_faces {
            pb.add_quad([quad[3], quad[2], quad[1], quad[0]], [-n[0], -n[1], 0.0], [1.0, 1.0, 1.0, 1.0], 0.9, 0.0);
        }
    }
    finish_mesh(id, pb, !back_faces)
}

/// A closed 0.3-cell emissive box, single- or double-sided, with its normals pointing out or in.
fn emissive_box(id: &str, inward: bool, double_sided: bool) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.set_texture(NO_MESH_TEX);
    pb.set_metallic(0.0);
    let (lo, hi) = (-0.15f32, 0.15f32);
    let sign = if inward { -1.0 } else { 1.0 };
    for axis in 0..3 {
        for side in [lo, hi] {
            let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
            let at = |a: f32, b: f32| {
                let mut p = [0.0f32; 3];
                p[axis] = side;
                p[u] = a;
                p[v] = b;
                p[2] += 0.15;
                p
            };
            let mut n = [0.0f32; 3];
            n[axis] = sign * side.signum();
            pb.add_quad([at(lo, lo), at(hi, lo), at(hi, hi), at(lo, hi)], n, [1.0, 1.0, 1.0, 1.0], 0.9, 0.0);
        }
    }
    finish_mesh(id, pb, double_sided)
}

fn frame_for(mesh: MeshAsset, world: &World) -> MeshGpuFrame {
    let id = mesh.id.clone();
    let mut reg = AssetRegistry::empty();
    reg.add_mesh(mesh, false).unwrap();
    let placement = MeshPlacement { mesh_id: &id, pose: Pose::new(0, 0.5, 0.5, 0.0), ..Default::default() };
    reg.build_gpu_frame(world, &[placement])
}

#[test]
fn crossed_double_sided_cards_always_fit_one_sphere_light() {
    let world = test_world();
    let mut rng = Rng::new(0x111);
    for cards in [2usize, 3] {
        let mut lumens: Option<f32> = None;
        for step in 0..32 {
            let yaw = step as f32 * 0.19635;
            // Unjittered cards measure the same flux at every yaw; jittered ones only need a light.
            for jitter in [0.0f32, 0.004] {
                let mesh = crossed_cards("flame", cards, yaw, jitter, &mut rng, false);
                let frame = frame_for(mesh, &world);
                assert_eq!(
                    frame.emissive_lights.len(),
                    1,
                    "{cards} crossed cards at yaw {yaw} (jitter {jitter}) must give one light"
                );
                let l = &frame.emissive_lights[0];
                assert_eq!(l.shape, EmissiveLightShape::Sphere);
                assert!(l.lumens > 0.0 && l.lumens.is_finite());
                if jitter == 0.0 {
                    let first = *lumens.get_or_insert(l.lumens);
                    assert!((l.lumens - first).abs() <= 1.0e-3 * first, "lumens {} vs {first} at yaw {yaw}", l.lumens);
                }
            }
        }
    }
}

#[test]
fn back_to_back_single_sided_cards_fit_a_sphere_light() {
    let world = test_world();
    let mut rng = Rng::new(0x112);
    for step in 0..32 {
        let yaw = step as f32 * 0.19635;
        let frame = frame_for(crossed_cards("flame_bb", 2, yaw, 0.004, &mut rng, true), &world);
        assert_eq!(frame.emissive_lights.len(), 1, "back-to-back crossed cards at yaw {yaw}");
        assert_eq!(frame.emissive_lights[0].shape, EmissiveLightShape::Sphere);
    }
}

#[test]
fn inward_facing_shell_is_still_left_unextracted_and_outward_box_is_a_sphere() {
    let world = test_world();
    let inward = frame_for(emissive_box("furnace", true, false), &world);
    assert!(inward.emissive_lights.is_empty(), "an inward-facing glowing shell must not become a sphere light");
    let outward = frame_for(emissive_box("lantern", false, false), &world);
    assert_eq!(outward.emissive_lights.len(), 1);
    assert_eq!(outward.emissive_lights[0].shape, EmissiveLightShape::Sphere);
}

// ---------------------------------------------------------------------------------------------
// Shape table (review of PR 175): what each emitter gets, and whether that equals the result of
// the hollow vote alone (the code before PR 175's follow-up), which decides every row where
// neither repair applies.
// ---------------------------------------------------------------------------------------------

use std::f32::consts::{PI, TAU};

/// One emissive triangle: corners, authored normal, double-sidedness and a brightness factor.
#[derive(Clone, Copy)]
struct Tri {
    p: [[f32; 3]; 3],
    n: [f32; 3],
    ds: bool,
    b: f32,
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn unit(v: [f32; 3]) -> [f32; 3] {
    let l = dot(v, v).sqrt();
    [v[0] / l, v[1] / l, v[2] / l]
}

fn lerp(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
}

/// A triangle whose normal and winding point toward `toward`.
fn tri(p: [[f32; 3]; 3], toward: [f32; 3], ds: bool, b: f32) -> Tri {
    let mut n = unit(cross(sub(p[1], p[0]), sub(p[2], p[0])));
    let mut p = p;
    if dot(n, toward) < 0.0 {
        n = [-n[0], -n[1], -n[2]];
        p = [p[0], p[2], p[1]];
    }
    Tri { p, n, ds, b }
}

fn quad(q: [[f32; 3]; 4], toward: [f32; 3], ds: bool, b: f32) -> Vec<Tri> {
    vec![tri([q[0], q[1], q[2]], toward, ds, b), tri([q[0], q[2], q[3]], toward, ds, b)]
}

/// One mesh with a material per (sidedness, brightness).
fn tri_mesh(id: &str, tris: &[Tri]) -> MeshAsset {
    let mut keys: Vec<(bool, u32)> = Vec::new();
    for t in tris {
        if !keys.contains(&(t.ds, t.b.to_bits())) {
            keys.push((t.ds, t.b.to_bits()));
        }
    }
    let mut parts = Vec::new();
    let mut mats = Vec::new();
    for (mi, k) in keys.iter().enumerate() {
        let mut pb = PartBuilder::new(0);
        pb.set_texture(NO_MESH_TEX);
        pb.set_metallic(0.0);
        for t in tris.iter().filter(|t| (t.ds, t.b.to_bits()) == *k) {
            pb.add_tri(t.p, t.n, [1.0, 1.0, 1.0, 1.0], 0.9, 0.0);
        }
        let mut part = pb.finish();
        part.surface.material = (mi + 1) as u16;
        parts.push(part);
        let b = f32::from_bits(k.1);
        mats.push(MeshMaterial {
            name: format!("glow{mi}"),
            emissive: [3.0 * b, 1.6 * b, 0.4 * b],
            roughness: 0.9,
            double_sided: k.0,
            ..MeshMaterial::default()
        });
    }
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish_full_with_options(
        id,
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        parts,
        Vec::new(),
        Vec::new(),
        MeshImportOptions { origin: MeshOrigin::Authored, ..MeshImportOptions::scale(1.0) },
    )
    .with_materials(mats)
}

/// UV sphere centred at `c`; `sign(segment, ring)` is +1 for a quad wound outward, -1 inward;
/// the top `skip_top_rings` rings are left out (an opening).
fn sphere(
    c: [f32; 3],
    r: f32,
    (segs, rings): (usize, usize),
    sign: &dyn Fn(usize, usize) -> f32,
    ds: bool,
    b: f32,
    skip_top_rings: usize,
) -> Vec<Tri> {
    let at = |i: usize, j: usize| {
        let phi = TAU * i as f32 / segs as f32;
        let th = PI * j as f32 / rings as f32;
        add(c, [r * th.sin() * phi.cos(), r * th.sin() * phi.sin(), r * th.cos()])
    };
    let mut out = Vec::new();
    for j in skip_top_rings..rings {
        for i in 0..segs {
            let q = [at(i, j), at(i, j + 1), at(i + 1, j + 1), at(i + 1, j)];
            let s = sign(i, j);
            let mid = [0, 1, 2].map(|k| s * ((q[0][k] + q[1][k] + q[2][k] + q[3][k]) / 4.0 - c[k]));
            for t in [[q[0], q[1], q[2]], [q[0], q[2], q[3]]] {
                let cr = cross(sub(t[1], t[0]), sub(t[2], t[0]));
                if dot(cr, cr) > 1.0e-14 {
                    out.push(tri(t, mid, ds, b));
                }
            }
        }
    }
    out
}

/// Open cylinder (a lamp shade) along z centred at `c`; `sign` +1 outward, -1 inward.
fn shade(c: [f32; 3], rad: f32, half_len: f32, segs: usize, sign: f32, ds: bool) -> Vec<Tri> {
    let mut out = Vec::new();
    for i in 0..segs {
        let (a0, a1) = (TAU * i as f32 / segs as f32, TAU * (i + 1) as f32 / segs as f32);
        let p = |a: f32, z: f32| add(c, [rad * a.cos(), rad * a.sin(), z]);
        let am = 0.5 * (a0 + a1);
        let toward = [sign * am.cos(), sign * am.sin(), 0.0];
        out.extend(quad([p(a0, -half_len), p(a1, -half_len), p(a1, half_len), p(a0, half_len)], toward, ds, 1.0));
    }
    out
}

/// Box `[-h, h]^2 x [0, 2h]`, `n x n` quads per face; `signs[2 axis + side]` +1 outward, -1
/// inward; `keep(axis, side, centre)` keeps a quad.
fn grid_box(h: f32, n: usize, signs: [f32; 6], ds: bool, keep: &dyn Fn(usize, f32, [f32; 3]) -> bool) -> Vec<Tri> {
    let mut out = Vec::new();
    for axis in 0..3 {
        for (k, side) in [-h, h].into_iter().enumerate() {
            let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
            let at = |a: f32, bb: f32| {
                let mut p = [0.0f32; 3];
                p[axis] = side;
                p[u] = a;
                p[v] = bb;
                p
            };
            let mut nrm = [0.0f32; 3];
            nrm[axis] = signs[axis * 2 + k] * side.signum();
            for i in 0..n {
                for j in 0..n {
                    let a0 = -h + 2.0 * h * i as f32 / n as f32;
                    let a1 = -h + 2.0 * h * (i + 1) as f32 / n as f32;
                    let b0 = -h + 2.0 * h * j as f32 / n as f32;
                    let b1 = -h + 2.0 * h * (j + 1) as f32 / n as f32;
                    if !keep(axis, side, at(0.5 * (a0 + a1), 0.5 * (b0 + b1))) {
                        continue;
                    }
                    let lift = |p: [f32; 3]| [p[0], p[1], p[2] + h];
                    let q = [lift(at(a0, b0)), lift(at(a1, b0)), lift(at(a1, b1)), lift(at(a0, b1))];
                    out.extend(quad(q, nrm, ds, 1.0));
                }
            }
        }
    }
    out
}

/// Two crossed double-sided flame cards through the z axis (0.3 x 0.5 cells).
fn crossed_card_tris() -> Vec<Tri> {
    let mut out = Vec::new();
    for k in 0..2 {
        let a = std::f32::consts::FRAC_PI_2 * k as f32 + 0.3;
        let (s, c) = a.sin_cos();
        let p = |along: f32, z: f32| [c * along, s * along, z];
        out.extend(quad([p(-0.15, 0.0), p(0.15, 0.0), p(0.15, 0.5), p(-0.15, 0.5)], [s, -c, 0.0], true, 1.0));
    }
    out
}

/// A 0.2 x 0.2 ember quad on the ground at z = 0.02, facing up or down.
fn ember(up: bool, ds: bool) -> Vec<Tri> {
    let q = [[-0.1, -0.1, 0.02], [0.1, -0.1, 0.02], [0.1, 0.1, 0.02], [-0.1, 0.1, 0.02]];
    quad(q, [0.0, 0.0, if up { 1.0 } else { -1.0 }], ds, 1.0)
}

/// Three double-sided cards (0.5 tall) standing on the sides of a triangle of side 0.3 around
/// the z axis, facing in (`sign` -1) or out. `welded`: neighbouring cards share their vertical
/// edges; otherwise each card stops 5 % short of the corners.
fn ring(sign: f32, welded: bool) -> Vec<Tri> {
    let corner = |k: usize| {
        let a = TAU * k as f32 / 3.0;
        let rc = 0.3 / 3.0f32.sqrt();
        [rc * a.cos(), rc * a.sin(), 0.0]
    };
    let mut out = Vec::new();
    for k in 0..3 {
        let (mut a, mut b) = (corner(k), corner((k + 1) % 3));
        if !welded {
            (a, b) = (lerp(a, b, 0.05), lerp(a, b, 0.95));
        }
        let mid = lerp(a, b, 0.5);
        let toward = [sign * mid[0], sign * mid[1], 0.0];
        let up = |p: [f32; 3]| [p[0], p[1], 0.5];
        out.extend(quad([a, b, up(b), up(a)], toward, true, 1.0));
    }
    out
}

/// Two double-sided cards leaning together, 0.3 wide, feet at x = +-0.2, top at height 0.45;
/// `gap` between their top edges (0 = they share the top edge). `sign` -1 faces in.
fn a_frame(sign: f32, gap: f32) -> Vec<Tri> {
    let g = 0.5 * gap;
    let mut out = quad(
        [[-0.2, -0.15, 0.0], [-0.2, 0.15, 0.0], [-g, 0.15, 0.45], [-g, -0.15, 0.45]],
        [-sign, 0.0, 0.3 * sign],
        true,
        1.0,
    );
    out.extend(quad(
        [[g, -0.15, 0.45], [g, 0.15, 0.45], [0.2, 0.15, 0.0], [0.2, -0.15, 0.0]],
        [sign, 0.0, 0.3 * sign],
        true,
        1.0,
    ));
    out
}

/// Three double-sided triangular cards leaning from a triangle of circumradius 0.2 on the ground
/// to an apex at height 0.45 (a teepee). `welded`: neighbouring cards share their edges to the
/// apex; otherwise each card is shrunk by 5 % toward its own centre. `sign` -1 faces in.
fn teepee(sign: f32, welded: bool) -> Vec<Tri> {
    let corner = |k: usize| {
        let a = TAU * k as f32 / 3.0;
        [0.2 * a.cos(), 0.2 * a.sin(), 0.0]
    };
    let apex = [0.0, 0.0, 0.45];
    let mut out = Vec::new();
    for k in 0..3 {
        let mut p = [corner(k), corner((k + 1) % 3), apex];
        let mid = [0, 1, 2].map(|c| (p[0][c] + p[1][c] + p[2][c]) / 3.0);
        if !welded {
            p = p.map(|q| lerp(mid, q, 0.95));
        }
        out.push(tri(p, [sign * mid[0], sign * mid[1], 0.0], true, 1.0));
    }
    out
}

/// `tris` scaled by `s` about the origin (the ground point under the shape).
fn scaled(tris: Vec<Tri>, s: f32) -> Vec<Tri> {
    tris.into_iter().map(|t| Tri { p: t.p.map(|q| q.map(|c| c * s)), ..t }).collect()
}

/// The reviewer's box `[-h, h]^2 x [0, 2h]` with face `f` subdivided `ns[f] x ns[f]`, every face
/// shrunk to its central `keep` share (panels with dark trim between them) and shifted by
/// `off[f]`; faces in `skip` are left out. `sign` -1 winds inward.
fn panel_box(h: f32, ns: [usize; 6], keep: f32, off: [[f32; 3]; 6], sign: f32, ds: bool, skip: &[usize]) -> Vec<Tri> {
    let mut out = Vec::new();
    for axis in 0..3 {
        for (k, side) in [-h, h].into_iter().enumerate() {
            let f = axis * 2 + k;
            if skip.contains(&f) {
                continue;
            }
            let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
            let n = ns[f];
            let at = |a: f32, bb: f32| {
                let mut p = [0.0f32; 3];
                p[axis] = side;
                p[u] = a * keep;
                p[v] = bb * keep;
                p[2] += h;
                [p[0] + off[f][0], p[1] + off[f][1], p[2] + off[f][2]]
            };
            let mut nrm = [0.0f32; 3];
            nrm[axis] = sign * side.signum();
            for i in 0..n {
                for j in 0..n {
                    let a0 = -h + 2.0 * h * i as f32 / n as f32;
                    let a1 = -h + 2.0 * h * (i + 1) as f32 / n as f32;
                    let b0 = -h + 2.0 * h * j as f32 / n as f32;
                    let b1 = -h + 2.0 * h * (j + 1) as f32 / n as f32;
                    out.extend(quad([at(a0, b0), at(a1, b0), at(a1, b1), at(a0, b1)], nrm, ds, 1.0));
                }
            }
        }
    }
    out
}

/// A double-sided torus (32 x 16 quads) around the z axis at height 0.3; `sign` -1 winds every
/// quad toward the tube's centre line.
fn torus(major: f32, minor: f32, sign: f32) -> Vec<Tri> {
    let (segs, rings) = (32usize, 16usize);
    let at = |i: usize, j: usize| {
        let (u, v) = (TAU * i as f32 / segs as f32, TAU * j as f32 / rings as f32);
        [
            (major + minor * v.cos()) * u.cos(),
            (major + minor * v.cos()) * u.sin(),
            0.3 + minor * v.sin(),
        ]
    };
    let mut out = Vec::new();
    for i in 0..segs {
        for j in 0..rings {
            let q = [at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)];
            let (um, vm) = (TAU * (i as f32 + 0.5) / segs as f32, TAU * (j as f32 + 0.5) / rings as f32);
            let toward = [sign * vm.cos() * um.cos(), sign * vm.cos() * um.sin(), sign * vm.sin()];
            out.extend(quad(q, toward, true, 1.0));
        }
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Got {
    None,
    Sphere,
    Other(usize),
}

fn lights_of(name: &str, tris: &[Tri]) -> Got {
    let world = test_world();
    let frame = frame_for(tri_mesh(name, tris), &world);
    match frame.emissive_lights.as_slice() {
        [] => Got::None,
        [l] if l.shape == EmissiveLightShape::Sphere => Got::Sphere,
        ls => Got::Other(ls.len()),
    }
}

/// The size below which an emitter cannot contain a viewer: the radius of the smallest sphere
/// around the default standing character's collision cylinder (see `emissive_room_min_radius`).
fn room_min_radius() -> f32 {
    use manifold_core::consts::{BODY_H, BODY_R};
    (BODY_R * BODY_R + 0.25 * BODY_H * BODY_H).sqrt()
}

/// Circumscribing radius around the flux centroid, as the fit computes it (flux = brightness x
/// area x sides; every row uses one colour).
fn circumscribing_radius(tris: &[Tri]) -> f32 {
    let (mut sum, mut wsum) = ([0.0f64; 3], 0.0f64);
    for t in tris {
        let area = 0.5
            * f64::from(
                dot(cross(sub(t.p[1], t.p[0]), sub(t.p[2], t.p[0])), cross(sub(t.p[1], t.p[0]), sub(t.p[2], t.p[0])))
                    .sqrt(),
            );
        let w = f64::from(t.b) * area * if t.ds { 2.0 } else { 1.0 };
        for c in 0..3 {
            sum[c] += w * f64::from(t.p[0][c] + t.p[1][c] + t.p[2][c]) / 3.0;
        }
        wsum += w;
    }
    let cen = sum.map(|s| (s / wsum) as f32);
    tris.iter().flat_map(|t| t.p).map(|p| dot(sub(p, cen), sub(p, cen)).sqrt()).fold(0.0, f32::max)
}

/// Which side of [`room_min_radius`] a row's emitter is on.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Size {
    /// Too small to contain a viewer: double-sided triangles do not vote.
    Small,
    /// Room-sized: decided as before the repairs, apart from the enclosure check.
    Room,
}

struct Row {
    name: String,
    tris: Vec<Tri>,
    size: Size,
    want: Got,
    /// The result before the repairs (9ae7320), recorded from running this table against that code.
    base: Got,
}

fn row(name: impl Into<String>, tris: Vec<Tri>, size: Size, want: Got, base: Got) -> Row {
    Row { name: name.into(), tris, size, want, base }
}

/// Every shape of the review tables.
fn shape_table() -> Vec<Row> {
    use Got::{None as Unlit, Sphere};
    use Size::{Room, Small};
    let all = |_: usize, _: f32, _: [f32; 3]| true;
    let open_top = |axis: usize, side: f32, _: [f32; 3]| !(axis == 2 && side > 0.0);
    let out1 = [1.0f32; 6];
    let in1 = [-1.0f32; 6];
    let half = [1.0, -1.0, -1.0, 1.0, 1.0, -1.0];
    let c = [0.0, 0.0, 0.2];
    let uv = (16usize, 10usize);
    let checker = |i: usize, j: usize| if (i + j).is_multiple_of(2) { 1.0 } else { -1.0 };
    let z = [[0.0f32; 3]; 6];
    let mut rows = vec![
        // Fires. Crossed cards abstain through the centroid, as before.
        row("crossed cards", crossed_card_tris(), Small, Sphere, Sphere),
        // The ember quad was the only voter, facing the centroid: unlit before. It blocks one
        // plane, less than half of the directions (the enclosure check).
        row("crossed cards + ember quad up", [crossed_card_tris(), ember(true, false)].concat(), Small, Sphere, Unlit),
        row(
            "crossed cards + ember quad down",
            [crossed_card_tris(), ember(false, false)].concat(),
            Small,
            Sphere,
            Sphere,
        ),
        row(
            "crossed cards + double-sided ember quad up",
            [crossed_card_tris(), ember(true, true)].concat(),
            Small,
            Sphere,
            Unlit,
        ),
        // Small card arrangements: double-sided cards do not vote, so either winding lights.
        row("small ring of 3 separate cards, inward", ring(-1.0, false), Small, Sphere, Unlit),
        row("small ring of 3 separate cards, outward", ring(1.0, false), Small, Sphere, Sphere),
        row("small ring of 3 welded cards, inward", ring(-1.0, true), Small, Sphere, Unlit),
        row("small ring of 3 welded cards, outward", ring(1.0, true), Small, Sphere, Sphere),
        row("small A-frame of 2 separate cards, inward", a_frame(-1.0, 0.02), Small, Sphere, Unlit),
        row("small A-frame of 2 separate cards, outward", a_frame(1.0, 0.02), Small, Sphere, Sphere),
        row("small A-frame sharing its top edge, inward", a_frame(-1.0, 0.0), Small, Sphere, Unlit),
        row("small A-frame sharing its top edge, outward", a_frame(1.0, 0.0), Small, Sphere, Sphere),
        row("small teepee of 3 separate cards, inward", teepee(-1.0, false), Small, Sphere, Unlit),
        row("small teepee of 3 separate cards, outward", teepee(1.0, false), Small, Sphere, Sphere),
        row("small teepee of 3 welded cards, inward", teepee(-1.0, true), Small, Sphere, Unlit),
        row("small teepee of 3 welded cards, outward", teepee(1.0, true), Small, Sphere, Sphere),
        // The same twice as large (room-sized): they vote by winding, as before. Authored inward
        // a large fire stays unlit (a documented limit: wind its cards outward).
        row("large ring of 3 separate cards, inward", scaled(ring(-1.0, false), 2.0), Room, Unlit, Unlit),
        row("large ring of 3 separate cards, outward", scaled(ring(1.0, false), 2.0), Room, Sphere, Sphere),
        row("large ring of 3 welded cards, inward", scaled(ring(-1.0, true), 2.0), Room, Unlit, Unlit),
        row("large A-frame of 2 separate cards, inward", scaled(a_frame(-1.0, 0.02), 2.0), Room, Unlit, Unlit),
        row("large A-frame of 2 separate cards, outward", scaled(a_frame(1.0, 0.02), 2.0), Room, Sphere, Sphere),
        row("large teepee of 3 welded cards, inward", scaled(teepee(-1.0, true), 2.0), Room, Unlit, Unlit),
        row("large teepee of 3 welded cards, outward", scaled(teepee(1.0, true), 2.0), Room, Sphere, Sphere),
        // Small closed double-sided shells: lit in every winding. Inward (a bulb exported with
        // flipped normals) was unlit before.
        row("small closed double-sided box, outward", grid_box(0.15, 1, out1, true, &all), Small, Sphere, Sphere),
        row("small closed double-sided box, inward", grid_box(0.15, 1, in1, true, &all), Small, Sphere, Unlit),
        row("small closed double-sided box, half flipped", grid_box(0.15, 1, half, true, &all), Small, Sphere, Sphere),
        row(
            "small double-sided UV sphere, outward",
            sphere(c, 0.15, uv, &|_, _| 1.0, true, 1.0, 0),
            Small,
            Sphere,
            Sphere,
        ),
        row(
            "small double-sided UV sphere, inward",
            sphere(c, 0.15, uv, &|_, _| -1.0, true, 1.0, 0),
            Small,
            Sphere,
            Unlit,
        ),
        row(
            "small double-sided UV sphere, checkerboard",
            sphere(c, 0.15, uv, &checker, true, 1.0, 0),
            Small,
            Sphere,
            Sphere,
        ),
        // Room-sized closed double-sided shells (the furnace class) vote by winding, as before;
        // half flipped is fitted and lights its cavity twice (documented).
        row("room closed double-sided box, outward", grid_box(0.5, 4, out1, true, &all), Room, Sphere, Sphere),
        row("room closed double-sided box, inward (furnace)", grid_box(0.5, 4, in1, true, &all), Room, Unlit, Unlit),
        row("room closed double-sided box, half flipped", grid_box(0.5, 4, half, true, &all), Room, Sphere, Sphere),
        row(
            "room double-sided UV sphere, inward",
            sphere([0.0, 0.0, 0.6], 0.6, uv, &|_, _| -1.0, true, 1.0, 0),
            Room,
            Unlit,
            Unlit,
        ),
        row(
            "room double-sided UV sphere, outward",
            sphere([0.0, 0.0, 0.6], 0.6, uv, &|_, _| 1.0, true, 1.0, 0),
            Room,
            Sphere,
            Sphere,
        ),
        // Single-sided shells: as before at any size.
        row("small closed single-sided box, inward", grid_box(0.15, 1, in1, false, &all), Small, Unlit, Unlit),
        row("small closed single-sided box, outward", grid_box(0.15, 1, out1, false, &all), Small, Sphere, Sphere),
        row("small single-sided inward cup", sphere(c, 0.15, uv, &|_, _| -1.0, false, 1.0, 5), Small, Unlit, Unlit),
        // Lamp: a single-sided shade glowing inward around a brighter bulb.
        row(
            "small single-sided inward shade + bright bulb",
            [
                shade(c, 0.15, 0.125, 24, -1.0, false),
                sphere(c, 0.03, (8, 6), &|_, _| 1.0, false, 20.0, 0),
            ]
            .concat(),
            Small,
            Sphere,
            Sphere,
        ),
        // The same lamp with a double-sided bulb (the glTF default) wound outward: the bulb's
        // outward votes outweigh the shade, so the vote is not hollow and the size rule (which only
        // overturns a hollow verdict) never runs: lit, as before.
        row(
            "small single-sided inward shade + bright double-sided bulb wound outward",
            [
                shade(c, 0.15, 0.125, 24, -1.0, false),
                sphere(c, 0.03, (8, 6), &|_, _| 1.0, true, 20.0, 0),
            ]
            .concat(),
            Small,
            Sphere,
            Sphere,
        ),
        // With the bulb wound inward the vote is hollow; without the double-sided bulb the shade
        // alone still says hollow and encloses more than half of the directions: unlit, as before.
        row(
            "small single-sided inward shade + bright double-sided bulb wound inward",
            [
                shade(c, 0.15, 0.125, 24, -1.0, false),
                sphere(c, 0.03, (8, 6), &|_, _| -1.0, true, 20.0, 0),
            ]
            .concat(),
            Small,
            Unlit,
            Unlit,
        ),
        // A small double-sided dome wound inward: lit (unlit before); room-sized: unlit as before.
        row(
            "small double-sided inward dome, top open",
            sphere(c, 0.15, uv, &|_, _| -1.0, true, 1.0, 2),
            Small,
            Sphere,
            Unlit,
        ),
        row(
            "room double-sided inward dome, top open",
            sphere([0.0, 0.0, 0.6], 0.6, uv, &|_, _| -1.0, true, 1.0, 2),
            Room,
            Unlit,
            Unlit,
        ),
        row(
            "small five-sided open box, single-sided inward",
            grid_box(0.15, 1, in1, false, &open_top),
            Small,
            Unlit,
            Unlit,
        ),
        row(
            "small five-sided open box, single-sided outward",
            grid_box(0.15, 1, out1, false, &open_top),
            Small,
            Sphere,
            Sphere,
        ),
        row(
            "small five-sided open box, double-sided inward",
            grid_box(0.15, 1, in1, true, &open_top),
            Small,
            Sphere,
            Unlit,
        ),
        row(
            "small five-sided open box, double-sided outward",
            grid_box(0.15, 1, out1, true, &open_top),
            Small,
            Sphere,
            Sphere,
        ),
        row(
            "room five-sided open box, double-sided inward",
            grid_box(0.5, 4, in1, true, &open_top),
            Room,
            Unlit,
            Unlit,
        ),
        row(
            "room five-sided open box, double-sided outward",
            grid_box(0.5, 4, out1, true, &open_top),
            Room,
            Sphere,
            Sphere,
        ),
        // The reviewer's V of two single-sided triangles glowing toward each other: more than half
        // of the directions blocked, unlit as before.
        row(
            "V of two inward single-sided triangles",
            vec![
                tri([[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.0, 0.0, 0.3]], [0.0, 1.0, 0.0], false, 1.0),
                tri([[0.0, 0.0, 0.0], [0.0, 0.2, 0.0], [0.0, 0.0, 0.3]], [1.0, 0.0, 0.0], false, 1.0),
            ],
            Small,
            Unlit,
            Unlit,
        ),
        // A small double-sided torus wound into its tube: its double-sided faces do not vote.
        row("small double-sided torus R 0.1 a 0.05, wound inward", torus(0.1, 0.05, -1.0), Small, Sphere, Unlit),
    ];
    // Thick (solidified) shells: outer sphere outward, inner sphere inward, one material.
    for ds in [false, true] {
        for k in [0.95f32, 0.9, 0.8] {
            let t = [
                sphere(c, 0.15, uv, &|_, _| 1.0, ds, 1.0, 0),
                sphere(c, 0.15 * k, uv, &|_, _| -1.0, ds, 1.0, 0),
            ]
            .concat();
            rows.push(row(format!("small thick shell inner/outer {k}, double-sided {ds}"), t, Small, Sphere, Sphere));
        }
    }
    // R30b-style lining (a 1-cell box, 20 x 20 quads a face), double-sided and wound inward, with
    // a centred door in the +x wall (share of the surface) or a larger opening.
    for (pct, half_w) in [(1.0f32, 0.12f32), (2.0, 0.17)] {
        let door = move |axis: usize, side: f32, p: [f32; 3]| {
            !(axis == 0 && side > 0.0 && p[1].abs() < half_w && p[2].abs() < half_w)
        };
        rows.push(row(
            format!("room double-sided inward lining, door {pct} %"),
            grid_box(0.5, 20, in1, true, &door),
            Room,
            Unlit,
            Unlit,
        ));
    }
    for (pct, cut) in [(20, 0.45f32), (45, 0.075)] {
        let opening = move |axis: usize, side: f32, p: [f32; 3]| !((axis == 0 && side > 0.0) || p[0] > cut);
        rows.push(row(
            format!("room double-sided inward lining, opening {pct} %"),
            grid_box(0.5, 20, in1, true, &opening),
            Room,
            Unlit,
            Unlit,
        ));
    }
    // The reviewer's unwelded linings and panel rooms (double-sided, wound inward), as before.
    let mut off = z;
    let jit = [3.0e-5f32, -2.0e-5, 4.0e-5, -3.0e-5, 2.5e-5, -4.0e-5];
    for f in 0..6 {
        off[f] = [jit[f], -jit[(f + 1) % 6], jit[(f + 2) % 6]];
    }
    for (name, t) in [
        ("lining welded 4x4", panel_box(0.5, [4; 6], 1.0, z, -1.0, true, &[])),
        ("lining with T-junctions (1, 1, 2, 2, 4, 3)", panel_box(0.5, [1, 1, 2, 2, 4, 3], 1.0, z, -1.0, true, &[])),
        ("lining with walls offset by about 3e-5 cells", panel_box(0.5, [4; 6], 1.0, off, -1.0, true, &[])),
        ("lining with hairline gaps (faces inset to 99.9 %)", panel_box(0.5, [4; 6], 0.999, z, -1.0, true, &[])),
        ("room of glowing panels with dark trim", panel_box(0.5, [2; 6], 0.8, z, -1.0, true, &[])),
        ("room of glowing panels with dark trim, floor dark", panel_box(0.5, [2; 6], 0.8, z, -1.0, true, &[4])),
        (
            "lining with T-junctions and a door (+x wall missing)",
            panel_box(0.5, [1, 1, 2, 2, 4, 3], 1.0, z, -1.0, true, &[1]),
        ),
    ] {
        rows.push(row(format!("room double-sided inward {name}"), t, Room, Unlit, Unlit));
    }
    // The reviewer's two single-sided cards leaning together, glowing on their inner faces.
    for h in [0.3f32, 0.45, 0.6, 0.8] {
        let mut t = quad(
            [[-0.2, -0.15, 0.0], [-0.2, 0.15, 0.0], [0.0, 0.15, h], [0.0, -0.15, h]],
            [1.0, 0.0, -0.3],
            false,
            1.0,
        );
        t.extend(quad(
            [[0.0, -0.15, h], [0.0, 0.15, h], [0.2, 0.15, 0.0], [0.2, -0.15, 0.0]],
            [-1.0, 0.0, -0.3],
            false,
            1.0,
        ));
        rows.push(row(format!("two single-sided leaning cards, inward, height {h}"), t, Small, Unlit, Unlit));
    }
    // The same pair double-sided at height 0.8: small, so its double-sided faces do not vote and it
    // gets a light (unlit before).
    let mut t =
        quad([[-0.2, -0.15, 0.0], [-0.2, 0.15, 0.0], [0.0, 0.15, 0.8], [0.0, -0.15, 0.8]], [1.0, 0.0, -0.3], true, 1.0);
    t.extend(quad(
        [[0.0, -0.15, 0.8], [0.0, 0.15, 0.8], [0.2, 0.15, 0.0], [0.2, -0.15, 0.0]],
        [-1.0, 0.0, -0.3],
        true,
        1.0,
    ));
    rows.push(row("two double-sided leaning cards sharing the top edge, inward, height 0.8", t, Small, Sphere, Unlit));
    // Exactly at the limit: a closed double-sided UV sphere wound inward, 2 % smaller and larger.
    let l = room_min_radius();
    for (name, s, size, want, base) in [
        ("just below", 0.98f32, Small, Sphere, Unlit),
        ("just above", 1.02, Room, Unlit, Unlit),
    ] {
        let r = l * s;
        let t = sphere([0.0, 0.0, r + 0.01], r, uv, &|_, _| -1.0, true, 1.0, 0);
        rows.push(row(format!("double-sided inward UV sphere {name} the size limit"), t, size, want, base));
    }
    rows
}

/// Each shape of the review tables gets the expected light, on the expected side of the size
/// limit, and no shape that the code before the repairs lit (9ae7320; its result per row is
/// recorded in the table) is left unlit: the repairs can only add a light.
#[test]
fn shape_table_gives_the_expected_lights() {
    let limit = room_min_radius();
    let mut wrong = Vec::new();
    let mut lost = Vec::new();
    for r in shape_table() {
        let got = lights_of(&r.name, &r.tris);
        let radius = circumscribing_radius(&r.tris);
        let size = if radius >= limit { Size::Room } else { Size::Small };
        eprintln!(
            "{:<76} r {:.3} {:<5} {:<8} {}",
            r.name,
            radius,
            format!("{size:?}"),
            format!("{got:?}"),
            if got == r.base { "as before" } else { "changed" }
        );
        if got != r.want || size != r.size {
            wrong.push(format!("{}: got {got:?} ({size:?}), want {:?} ({:?})", r.name, r.want, r.size));
        }
        if r.base != Got::None && got == Got::None {
            lost.push(r.name.clone());
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
    assert!(lost.is_empty(), "lit before the repairs, unlit now: {lost:#?}");
}
