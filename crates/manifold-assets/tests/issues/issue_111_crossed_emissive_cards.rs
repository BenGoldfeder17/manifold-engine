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

/// On a closed shell the winding carries the author's intent even when the material is
/// double-sided (glTF exporters mark most materials double-sided). Wound outward it is an object
/// seen from outside, a bulb or orb, and fits one sphere light, as before #111. Wound inward it is
/// a lining seen from inside (a furnace, as in the R30b closed-furnace test), whose cavity a
/// sphere light at its centre would light a second time: no light.
#[test]
fn closed_double_sided_shell_follows_its_winding() {
    let world = test_world();
    for (name, faces) in [
        ("box", box_faces(0.15, [1.0; 6], true, true)),
        ("sphere", uv_sphere_faces(0.15, |_, _| 1.0)),
    ] {
        let frame = frame_for(glow_mesh(&format!("bulb_{name}"), &faces), &world);
        assert_eq!(frame.emissive_lights.len(), 1, "a closed double-sided {name} wound outward is a bulb");
        assert_eq!(frame.emissive_lights[0].shape, EmissiveLightShape::Sphere);
    }
    for (name, faces) in [
        ("box", box_faces(0.15, [-1.0; 6], true, true)),
        ("sphere", uv_sphere_faces(0.15, |_, _| -1.0)),
    ] {
        let frame = frame_for(glow_mesh(&format!("lining_{name}"), &faces), &world);
        assert!(frame.emissive_lights.is_empty(), "a closed double-sided {name} wound inward is a lining");
    }
}

/// A closed double-sided shell with half its faces flipped has no winding to go by: it is left
/// unlit rather than fitted with a sphere light that would light its cavity twice.
#[test]
fn closed_double_sided_shell_of_mixed_winding_gets_no_light() {
    let world = test_world();
    for (name, faces) in [
        ("box", box_faces(0.15, [1.0, -1.0, -1.0, 1.0, 1.0, -1.0], true, true)),
        ("sphere", uv_sphere_faces(0.15, |i, j| if (i + j) % 2 == 0 { 1.0 } else { -1.0 })),
    ] {
        let frame = frame_for(glow_mesh(&format!("mixed_{name}"), &faces), &world);
        assert!(frame.emissive_lights.is_empty(), "a closed double-sided {name} of mixed winding");
    }
}

/// A double-sided UV sphere of radius `r` centred at `(0, 0, r)`, 16 segments by 8 rings;
/// `sign(segment, ring)` is +1 for a quad wound outward, -1 for one wound inward.
fn uv_sphere_faces(r: f32, sign: impl Fn(usize, usize) -> f32) -> Vec<Face> {
    let (segs, rings) = (16usize, 8usize);
    let at = |i: usize, j: usize| {
        let phi = std::f32::consts::TAU * i as f32 / segs as f32;
        let theta = std::f32::consts::PI * j as f32 / rings as f32;
        [r * theta.sin() * phi.cos(), r * theta.sin() * phi.sin(), r + r * theta.cos()]
    };
    let mut out = Vec::new();
    for j in 0..rings {
        for i in 0..segs {
            // Corners wound so the quad's normal points out of the sphere (`face` checks the
            // winding from the first three corners, so the poles start on a non-degenerate edge).
            let q = [at(i, j), at(i, j + 1), at(i + 1, j + 1), at(i + 1, j)];
            let q = if j == 0 {
                [q[1], q[2], q[3], q[0]]
            } else if j == rings - 1 {
                [q[3], q[0], q[1], q[2]]
            } else {
                q
            };
            let mut f = face(q, 1.0, true);
            let mid = [0, 1, 2].map(|k| (q[0][k] + q[1][k] + q[2][k] + q[3][k]) / 4.0 - if k == 2 { r } else { 0.0 });
            if f.normal[0] * mid[0] + f.normal[1] * mid[1] + f.normal[2] * mid[2] < 0.0 {
                f = face(q, -1.0, true);
            }
            if sign(i, j) < 0.0 {
                f = face(f.quad, -1.0, true);
            }
            out.push(f);
        }
    }
    out
}

/// One glowing face of a test mesh: a quad, the side its normal points to, and its sidedness.
#[derive(Clone, Copy)]
struct Face {
    quad: [[f32; 3]; 4],
    normal: [f32; 3],
    double_sided: bool,
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn unit(v: [f32; 3]) -> [f32; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    [v[0] / l, v[1] / l, v[2] / l]
}

/// A face whose normal is `sign` times the quad's own winding normal, wound to match it.
fn face(quad: [[f32; 3]; 4], sign: f32, double_sided: bool) -> Face {
    let n = unit(cross(sub(quad[1], quad[0]), sub(quad[2], quad[0])));
    let (quad, normal) =
        if sign >= 0.0 { (quad, n) } else { ([quad[3], quad[2], quad[1], quad[0]], [-n[0], -n[1], -n[2]]) };
    Face { quad, normal, double_sided }
}

/// One mesh of glowing faces: single-sided ones use material 1, double-sided ones material 2.
fn glow_mesh(id: &str, faces: &[Face]) -> MeshAsset {
    let mut parts = Vec::new();
    for (material, double_sided) in [(1u16, false), (2u16, true)] {
        let mut pb = PartBuilder::new(0);
        pb.set_texture(NO_MESH_TEX);
        pb.set_metallic(0.0);
        let mut any = false;
        for f in faces.iter().filter(|f| f.double_sided == double_sided) {
            pb.add_quad(f.quad, f.normal, [1.0, 1.0, 1.0, 1.0], 0.9, 0.0);
            any = true;
        }
        if any {
            let mut part = pb.finish();
            part.surface.material = material;
            parts.push(part);
        }
    }
    let glow = |name: &str, double_sided: bool| MeshMaterial {
        name: name.into(),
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
        parts,
        Vec::new(),
        Vec::new(),
        MeshImportOptions { origin: MeshOrigin::Authored, ..MeshImportOptions::scale(1.0) },
    )
    .with_materials(vec![glow("glow_1s", false), glow("glow_2s", true)])
}

/// The six faces of a cube of half-size `h` centred at `(0, 0, h)`, in the order -x, +x, -y, +y,
/// -z, +z; `signs[k]` is +1 for a face whose normal points out of the cube, -1 for one pointing in.
/// Without `closed` the +z face is left out.
fn box_faces(h: f32, signs: [f32; 6], double_sided: bool, closed: bool) -> Vec<Face> {
    let mut out = Vec::new();
    for axis in 0..3 {
        for (k, side) in [-h, h].into_iter().enumerate() {
            if !closed && axis == 2 && k == 1 {
                continue;
            }
            let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
            let at = |a: f32, b: f32| {
                let mut p = [0.0f32; 3];
                p[axis] = side;
                p[u] = a;
                p[v] = b;
                p[2] += h;
                p
            };
            // (u, v) corners wind about +axis; flip so the base normal points out of the cube.
            let quad = [at(-h, -h), at(h, -h), at(h, h), at(-h, h)];
            let out_sign = side.signum() * signs[axis * 2 + k];
            out.push(face(quad, out_sign, double_sided));
        }
    }
    out
}

/// Two crossed double-sided flame cards (0.3 x 0.5 cells, standing on z = 0).
fn flame_card_faces() -> Vec<Face> {
    let mut out = Vec::new();
    for k in 0..2 {
        let a = std::f32::consts::FRAC_PI_2 * k as f32 + 0.3;
        let (s, c) = a.sin_cos();
        let p = |along: f32, z: f32| [c * along, s * along, z];
        out.push(face([p(-0.15, 0.0), p(0.15, 0.0), p(0.15, 0.5), p(-0.15, 0.5)], 1.0, true));
    }
    out
}

/// A 0.2 x 0.2 ember quad lying on the ground at z = 0.02, facing up (`up`) or down.
fn ember_face(up: bool, double_sided: bool) -> Face {
    let quad = [[-0.1, -0.1, 0.02], [0.1, -0.1, 0.02], [0.1, 0.1, 0.02], [-0.1, 0.1, 0.02]];
    face(quad, if up { 1.0 } else { -1.0 }, double_sided)
}

fn assert_one_light(faces: &[Face], what: &str) {
    let world = test_world();
    let frame = frame_for(glow_mesh("fire", faces), &world);
    assert_eq!(frame.emissive_lights.len(), 1, "{what} must give one light");
    assert!(frame.emissive_lights[0].lumens > 0.0, "{what}");
}

fn assert_no_light(faces: &[Face], what: &str) {
    let world = test_world();
    let frame = frame_for(glow_mesh("cavity", faces), &world);
    assert!(frame.emissive_lights.is_empty(), "{what} must give no light");
}

/// A campfire of crossed flame cards over a flat ember quad, one mesh: the cards abstain and the
/// ember quad (below the centroid, so facing it) does not surround anything, so the fire lights
/// the scene whichever way the quad faces and whatever its sidedness.
#[test]
fn crossed_cards_over_an_ember_quad_light_the_scene() {
    for up in [true, false] {
        for double_sided in [false, true] {
            let mut faces = flame_card_faces();
            faces.push(ember_face(up, double_sided));
            assert_one_light(&faces, &format!("cards over an ember quad (up {up}, double-sided {double_sided})"));
        }
    }
    let world = test_world();
    let mut faces = flame_card_faces();
    faces.push(ember_face(true, false));
    let frame = frame_for(glow_mesh("campfire", &faces), &world);
    assert_eq!(frame.emissive_lights[0].shape, EmissiveLightShape::Sphere);
}

/// Three double-sided cards standing in a triangle (side 0.3) around the fire's axis: a ring open
/// at top and bottom, lit the same whether the cards were authored facing in or out.
#[test]
fn ring_of_off_centre_cards_lights_whatever_its_winding() {
    for sign in [1.0f32, -1.0] {
        let mut faces = Vec::new();
        let r = 0.3 / (2.0 * 3.0f32.sqrt());
        for k in 0..3 {
            let a = std::f32::consts::TAU * k as f32 / 3.0;
            let (s, c) = a.sin_cos();
            // Card k: tangent to the inscribed circle at angle `a`, 0.3 wide, 0.5 tall.
            let p = |along: f32, z: f32| [c * r - s * along, s * r + c * along, z];
            // Base winding normal points outward (+radial); `sign` -1 points it inward.
            faces.push(face([p(-0.15, 0.0), p(0.15, 0.0), p(0.15, 0.5), p(-0.15, 0.5)], sign, true));
        }
        assert_one_light(&faces, &format!("a ring of three cards authored with sign {sign}"));
    }
}

/// Two double-sided cards leaning together (an A-frame), authored either way.
#[test]
fn a_frame_of_cards_lights_whatever_its_winding() {
    for sign in [1.0f32, -1.0] {
        let faces = [
            face([[-0.2, -0.15, 0.0], [-0.2, 0.15, 0.0], [0.0, 0.15, 0.45], [0.0, -0.15, 0.45]], sign, true),
            face([[0.0, -0.15, 0.45], [0.0, 0.15, 0.45], [0.2, 0.15, 0.0], [0.2, -0.15, 0.0]], sign, true),
        ];
        assert_one_light(&faces, &format!("an A-frame authored with sign {sign}"));
    }
}

/// A box open at the top. Single-sided faces looking in glow only into the box and out of its
/// opening: a sphere light at its centre would light the outside, so it is left out (as before
/// #111). Double-sided faces glow outward too and do not close around the centre: one sphere
/// light, whatever the winding. Single-sided faces looking out: one sphere light.
#[test]
fn five_sided_open_box() {
    assert_no_light(&box_faces(0.15, [-1.0; 6], false, false), "a single-sided open box glowing inward");
    assert_one_light(&box_faces(0.15, [1.0; 6], false, false), "a single-sided open box glowing outward");
    assert_one_light(&box_faces(0.15, [-1.0; 6], true, false), "a double-sided open box authored inward");
    assert_one_light(&box_faces(0.15, [1.0; 6], true, false), "a double-sided open box authored outward");
}

/// A closed single-sided shell looking in gets no light; looking out (a lantern) one sphere light.
#[test]
fn closed_single_sided_shells() {
    assert_no_light(&box_faces(0.15, [-1.0; 6], false, true), "a closed single-sided inward shell");
    assert_one_light(&box_faces(0.15, [1.0; 6], false, true), "a closed single-sided outward lantern");
}
