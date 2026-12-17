//! Issue #158: a wire (tube along a polyline) for `PartBuilder` and mesh recipes.

use manifold_assets::{CoordSpace, MeshAsset, MeshNode, MeshPart, MeshPartRecipe, MeshRecipe, PartBuilder};
use std::collections::HashMap;

const WHITE: [f32; 4] = [1.0, 1.0, 1.0, 1.0];

fn wire(points: &[[f32; 3]], radius: f32, sides: usize) -> (MeshPart, usize) {
    let mut pb = PartBuilder::new(0);
    let n = pb.add_wire_sides(points, radius, sides, WHITE, 0.6, 0.0);
    assert_eq!(n, pb.tri_count());
    (pb.finish(), n)
}

/// Every edge of a closed surface is used by exactly two triangles, once in each direction.
fn assert_closed(part: &MeshPart) {
    let key = |p: [f32; 3]| p.map(|c| (c * 1.0e5).round() as i64);
    let mut edges: HashMap<([i64; 3], [i64; 3]), i32> = HashMap::new();
    for t in &part.tris {
        let p = t.indices.map(|i| key(part.vertices[i as usize].pos));
        for (a, b) in [(p[0], p[1]), (p[1], p[2]), (p[2], p[0])] {
            *edges.entry((a, b)).or_default() += 1;
        }
    }
    for ((a, b), n) in &edges {
        assert_eq!(*n, 1, "edge {a:?}->{b:?} used {n} times in one direction");
        assert_eq!(edges.get(&(*b, *a)), Some(&1), "edge {a:?}->{b:?} has no opposite");
    }
}

fn dist_to_segment(p: [f32; 3], a: [f32; 3], b: [f32; 3]) -> f32 {
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ap = [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
    let t = ((ap[0] * ab[0] + ap[1] * ab[1] + ap[2] * ab[2]) / (ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2]))
        .clamp(0.0, 1.0);
    let d = [ap[0] - ab[0] * t, ap[1] - ab[1] * t, ap[2] - ab[2] * t];
    (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
}

#[test]
fn a_straight_wire_is_a_closed_tube_of_the_given_radius() {
    let pts = [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
    let (part, n) = wire(&pts, 0.01, 6);
    assert_eq!(n, 2 * 6 + 2 * 6, "2 * sides * segments + 2 * sides");
    assert_closed(&part);
    for v in &part.vertices {
        let r = (v.pos[0] * v.pos[0] + v.pos[1] * v.pos[1]).sqrt();
        assert!(r < 1.0e-6 || (r - 0.01).abs() < 1.0e-6, "radius {r}");
        assert!((-1.0e-6..=1.0 + 1.0e-6).contains(&v.pos[2]));
        let len = (v.normal[0] * v.normal[0] + v.normal[1] * v.normal[1] + v.normal[2] * v.normal[2]).sqrt();
        assert!((len - 1.0).abs() < 1.0e-4, "unit normals, got {len}");
        assert!((0.0..=1.0).contains(&v.uv[0]) && (0.0..=1.0).contains(&v.uv[1]));
    }
    // Faces point outward: each triangle's geometric normal agrees with its vertex normals.
    for t in &part.tris {
        let [a, b, c] = t.indices.map(|i| part.vertices[i as usize]);
        let e1 = [b.pos[0] - a.pos[0], b.pos[1] - a.pos[1], b.pos[2] - a.pos[2]];
        let e2 = [c.pos[0] - a.pos[0], c.pos[1] - a.pos[1], c.pos[2] - a.pos[2]];
        let g = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        for v in [a, b, c] {
            assert!(g[0] * v.normal[0] + g[1] * v.normal[1] + g[2] * v.normal[2] > 0.0, "inward-facing triangle");
        }
    }
    assert_eq!(wire(&pts, 0.01, 4).1, PartBuilder::new(0).add_wire(&pts, 0.01, WHITE, 0.6, 0.0), "add_wire = 4 sides");
}

#[test]
fn a_bent_wire_is_mitred_closed_and_keeps_its_radius_along_the_segments() {
    let pts = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [1.0, 1.0, 1.0],
        [0.2, 1.4, 1.6],
    ];
    let r = 0.02;
    let (part, n) = wire(&pts, r, 8);
    assert_eq!(n, 2 * 8 * 4 + 2 * 8);
    assert_closed(&part);
    for v in &part.vertices {
        let d = pts.windows(2).map(|w| dist_to_segment(v.pos, w[0], w[1])).fold(f32::MAX, f32::min);
        // On the line (cap centres) or between the radius and the mitre limit (a right-angle
        // mitre reaches sqrt(2) radii from the corner).
        assert!(d < 1.0e-6 || (d > r * 0.7 && d < r * 1.5), "vertex {:?} is {d} from the line", v.pos);
    }
    // `u` runs along the whole line: both ends are present.
    let us: Vec<f32> = part.vertices.iter().map(|v| v.uv[0]).collect();
    assert!(us.contains(&0.0) && us.iter().any(|u| (*u - 1.0).abs() < 1.0e-6));
}

#[test]
fn bad_input_is_skipped_or_adds_nothing() {
    let nan = f32::NAN;
    // Duplicate and non-finite points are skipped; two good points remain.
    let (part, n) = wire(&[[0.0; 3], [0.0; 3], [nan, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], 0.01, 4);
    assert_eq!(n, 16);
    assert_closed(&part);
    assert!(part.vertices.iter().all(|v| v.pos.iter().all(|c| c.is_finite())));
    for (points, radius) in [
        (vec![[0.0; 3]], 0.01),
        (vec![[0.0; 3], [0.0; 3]], 0.01),
        (vec![], 0.01),
        (vec![[0.0; 3], [0.0, 0.0, 1.0]], 0.0),
        (vec![[0.0; 3], [0.0, 0.0, 1.0]], -1.0),
        (vec![[0.0; 3], [0.0, 0.0, 1.0]], nan),
    ] {
        assert_eq!(wire(&points, radius, 4).1, 0, "{points:?} r={radius}");
    }
    // A line that doubles back on itself still gives finite geometry.
    let (back, n) = wire(&[[0.0; 3], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0001]], 0.01, 4);
    assert_eq!(n, 2 * 4 * 2 + 8);
    assert!(back.vertices.iter().all(|v| v.pos.iter().all(|c| c.is_finite() && c.abs() < 2.0)));
    // The side count is clamped.
    assert_eq!(wire(&[[0.0; 3], [0.0, 0.0, 1.0]], 0.01, 1).1, 2 * 3 + 2 * 3);
    assert_eq!(wire(&[[0.0; 3], [0.0, 0.0, 1.0]], 0.01, 1000).1, 2 * 32 + 2 * 32);
}

#[test]
fn a_wire_makes_a_mesh_and_a_recipe_shape() {
    let (part, n) = wire(&[[0.0, 0.0, 0.0], [0.5, 0.0, 0.3], [1.0, 0.0, 0.0]], 0.005, 4);
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    let mesh = MeshAsset::finish("rope", CoordSpace::ManifoldZUp, nodes, vec![part], None, 0.3);
    assert_eq!(mesh.rest_bvh.tris.len(), n);
    assert!(mesh.rest_bvh.tris.iter().any(|t| !t.is_flat()), "the tube is smooth-shaded");

    let recipe: MeshRecipe = toml::from_str(
        r##"
id = "clothes_line"
real_scale = true
[[parts]]
shape = "wire"
radius = 0.01
points = [[0.0, 0.0, 1.0], [1.0, 0.0, 0.9], [2.0, 0.0, 1.0]]
color = "#303030"
[[parts]]
shape = "wire"
pos = [0.0, 0.0, 0.0]
pos2 = [0.0, 0.0, 1.0]
sides = 6
"##,
    )
    .unwrap();
    let mesh = recipe.compile().unwrap();
    assert_eq!(mesh.rest_bvh.tris.len(), (2 * 4 * 2 + 8) + (2 * 6 + 12));
    let text = toml::to_string(&recipe).unwrap();
    assert!(text.contains("points = [["), "{text}");
    let bad = MeshRecipe {
        id: "bad_wire".into(),
        parts: vec![MeshPartRecipe { shape: "wire".into(), points: vec![[0.0; 3]], ..MeshPartRecipe::default() }],
        ..MeshRecipe::default()
    };
    let err = bad.compile().unwrap_err();
    assert!(err.contains("wire needs at least two"), "{err}");
}
