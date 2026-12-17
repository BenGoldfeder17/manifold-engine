//! Issue 137: recipe primitives are made of the triangles that show: real apexes and poles, caps
//! of `n - 2` triangles, capsule ends that are half spheres, and low minimums.

use std::collections::BTreeMap;

use manifold_assets::math::QUAT_IDENTITY;
use manifold_assets::{
    CoordSpace, GpuMeshTri, MeshAsset, MeshImportOptions, MeshNode, MeshRecipe, PartBuilder, mesh_recipe_from_template,
};

const WHITE: [f32; 4] = [1.0; 4];

fn recipe_tris(part: &str) -> Vec<GpuMeshTri> {
    let src = format!("id = \"lean\"\nscale = 1.0\nkeep_origin = true\n[[parts]]\n{part}\n");
    let r: MeshRecipe = toml::from_str(&src).unwrap_or_else(|e| panic!("recipe does not parse: {e}\n{src}"));
    r.compile().unwrap_or_else(|e| panic!("recipe does not compile: {e}\n{src}")).rest_triangles()
}

fn built(f: impl FnOnce(&mut PartBuilder)) -> Vec<GpuMeshTri> {
    let mut pb = PartBuilder::new(0);
    f(&mut pb);
    MeshAsset::finish_full_with_options(
        "lean",
        "test",
        "",
        CoordSpace::ManifoldZUp,
        vec![MeshNode::from_trs("root", None, [0.0; 3], QUAT_IDENTITY, [1.0; 3])],
        vec![pb.finish()],
        Vec::new(),
        Vec::new(),
        MeshImportOptions::scale(1.0).keep_origin(),
    )
    .rest_triangles()
}

fn corners(t: &GpuMeshTri) -> [[f32; 3]; 3] {
    let add = |a: [f32; 3], b: [f32; 3]| [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
    [t.v0, add(t.v0, t.e1), add(t.v0, t.e2)]
}

fn area(t: &GpuMeshTri) -> f32 {
    let c = [
        t.e1[1] * t.e2[2] - t.e1[2] * t.e2[1],
        t.e1[2] * t.e2[0] - t.e1[0] * t.e2[2],
        t.e1[0] * t.e2[1] - t.e1[1] * t.e2[0],
    ];
    0.5 * (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt()
}

fn bounds(tris: &[GpuMeshTri]) -> ([f32; 3], [f32; 3]) {
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for p in tris.iter().flat_map(corners) {
        for a in 0..3 {
            lo[a] = lo[a].min(p[a]);
            hi[a] = hi[a].max(p[a]);
        }
    }
    (lo, hi)
}

fn near(a: [f32; 3], b: [f32; 3], eps: f32) -> bool {
    (0..3).all(|i| (a[i] - b[i]).abs() <= eps)
}

/// Every edge is shared by exactly two triangles (a closed surface), and no triangle is empty.
fn assert_closed(tris: &[GpuMeshTri], what: &str) {
    let key = |p: [f32; 3]| p.map(|c| (c as f64 * 1.0e5).round() as i64);
    let mut edges: BTreeMap<([i64; 3], [i64; 3]), usize> = BTreeMap::new();
    for t in tris {
        assert!(area(t) > 1.0e-7, "{what}: a triangle without area ({:?})", corners(t));
        let c = corners(t).map(key);
        for k in 0..3 {
            let (a, b) = (c[k], c[(k + 1) % 3]);
            *edges.entry(if a < b { (a, b) } else { (b, a) }).or_default() += 1;
        }
    }
    let open = edges.values().filter(|&&n| n != 2).count();
    assert_eq!(open, 0, "{what}: {open} of {} edges are not shared by exactly two triangles", edges.len());
}

#[test]
fn recipe_shapes_cost_what_they_show() {
    // (part, triangles): `n` sides.
    let cases: &[(&str, usize)] = &[
        // Sphere: 2 * sectors * (rings - 1); the least is a double pyramid of 6.
        ("shape = \"sphere\"\nsides = 3\nrings = 2", 6),
        ("shape = \"sphere\"\nsides = 4", 8),
        ("shape = \"sphere\"\nsides = 6", 24),
        ("shape = \"sphere\"\nsides = 8", 48),
        ("shape = \"sphere\"", 120),
        ("shape = \"sphere\"\nsides = 16\nrings = 4", 96),
        // Capsule: 2n for the tube and n * (2 * rings - 1) for each end.
        ("shape = \"capsule\"\nsides = 3", 12),
        ("shape = \"capsule\"\nsides = 6", 24),
        ("shape = \"capsule\"\nsides = 8", 64),
        ("shape = \"capsule\"", 144),
        ("shape = \"capsule\"\nrings = 1", 48),
        // Crystal: two real points, 2n.
        ("shape = \"crystal\"", 12),
        ("shape = \"crystal\"\nsides = 3", 6),
        ("shape = \"crystal\"\nsides = 8", 16),
        // Cylinder and frustum: 2n for the wall, n - 2 for each cap.
        ("shape = \"cylinder\"", 44),
        ("shape = \"cylinder\"\naxis = \"x\"", 44),
        ("shape = \"cylinder\"\naxis = \"y\"", 44),
        ("shape = \"cylinder\"\nsides = 3", 8),
        ("shape = \"cylinder\"\naxis = \"x\"\nsides = 3", 8),
        ("shape = \"cylinder\"\ncaps = false", 24),
        ("shape = \"cylinder\"\nsides = 6\ncaps = false", 12),
        ("shape = \"frustum\"", 44),
        ("shape = \"frustum\"\nsides = 8\ncaps = false", 16),
        // Cone and pyramid: n for the wall, n - 2 for the base.
        ("shape = \"cone\"", 22),
        ("shape = \"cone\"\nsides = 3", 4),
        ("shape = \"cone\"\nsides = 6\ncaps = false", 6),
        ("shape = \"pyramid\"", 6),
        ("shape = \"pyramid\"\ncaps = false", 4),
        ("shape = \"pyramid\"\nsides = 5", 8),
        ("shape = \"pyramid\"\nsides = 3", 4),
        ("shape = \"box\"", 12),
    ];
    for (part, count) in cases {
        let tris = recipe_tris(part);
        assert_eq!(tris.len(), *count, "{part}");
        for t in &tris {
            assert!(area(t) > 1.0e-7, "{part}: a triangle without area");
        }
        if !part.contains("caps = false") {
            assert_closed(&tris, part);
        }
    }
}

#[test]
fn the_old_primitives_spend_more_on_the_same_shapes() {
    // What recipes compiled to before: the counts in the issue.
    let old_sphere = built(|pb| pb.add_uv_sphere([0.0; 3], 0.2, 6, 8, WHITE, 0.5, 0.0));
    assert_eq!(old_sphere.len(), 96, "the smallest sphere a recipe could make");
    assert_eq!(old_sphere.iter().filter(|t| area(t) < 1.0e-8).count(), 16, "two empty triangles per pole sector");
    let old_cylinder = built(|pb| pb.add_frustum_z([0.0, 0.0], 0.0, 0.5, 0.18, 0.18, 12, WHITE, 0.5, 0.0));
    assert_eq!(old_cylinder.len(), 48);
    let old_crystal = built(|pb| {
        pb.add_frustum_z([0.0, 0.0], 0.0, 0.21, 0.002, 0.16, 6, WHITE, 0.5, 0.0);
        pb.add_frustum_z([0.0, 0.0], 0.21, 0.42, 0.16, 0.002, 6, WHITE, 0.5, 0.0);
    });
    assert_eq!(old_crystal.len(), 48);

    // The lean ones make the same outline from fewer.
    let sphere = built(|pb| pb.add_sphere_lean([0.0; 3], 0.2, 6, 8, WHITE, 0.5, 0.0));
    assert_eq!(sphere.len(), 80);
    let (olo, ohi) = bounds(&old_sphere);
    let (lo, hi) = bounds(&sphere);
    assert!(near(lo, olo, 1e-5) && near(hi, ohi, 1e-5));

    let cylinder = built(|pb| pb.add_frustum_lean([0.0, 0.0], 0.0, 0.5, 0.18, 0.18, 12, true, true, WHITE, 0.5, 0.0));
    assert_eq!(cylinder.len(), 44);
    let (olo, ohi) = bounds(&old_cylinder);
    let (lo, hi) = bounds(&cylinder);
    assert!(near(lo, olo, 1e-6) && near(hi, ohi, 1e-6));
    let total = |tris: &[GpuMeshTri]| tris.iter().map(area).sum::<f32>();
    assert!((total(&cylinder) - total(&old_cylinder)).abs() < 1e-5, "the same surface, caps included");

    let crystal = built(|pb| pb.add_bipyramid([0.0, 0.0], 0.0, 0.42, 0.16, 6, WHITE, 0.5, 0.0));
    assert_eq!(crystal.len(), 12);
    let (lo, hi) = bounds(&crystal);
    assert!(near(lo, [-0.16, -0.138_564, 0.0], 1e-5) && near(hi, [0.16, 0.138_564, 0.42], 1e-5), "{lo:?}..{hi:?}");
    assert_closed(&crystal, "bipyramid");
}

#[test]
fn lean_frusta_have_real_apexes_at_either_end() {
    // Point up, point down, and upside-down arguments.
    let up = built(|pb| pb.add_frustum_lean([0.0, 0.0], 0.0, 1.0, 0.5, 0.0, 8, true, true, WHITE, 0.5, 0.0));
    let down = built(|pb| pb.add_frustum_lean([0.0, 0.0], 0.0, 1.0, 0.0, 0.5, 8, true, true, WHITE, 0.5, 0.0));
    let swapped = built(|pb| pb.add_frustum_lean([0.0, 0.0], 1.0, 0.0, 0.5, 0.0, 8, true, true, WHITE, 0.5, 0.0));
    for (tris, what) in [(&up, "point up"), (&down, "point down"), (&swapped, "z1 below z0")] {
        assert_eq!(tris.len(), 8 + 6, "{what}");
        assert_closed(tris, what);
    }
    // `add_frustum_z` with a point at the bottom makes a degenerate quad per side instead.
    let old = built(|pb| pb.add_frustum_z([0.0, 0.0], 0.0, 1.0, 0.0, 0.5, 8, WHITE, 0.5, 0.0));
    assert_eq!(old.len(), 24);
    // Faces point outward: away from the axis, or along it on a cap.
    for t in up.iter().chain(&down).chain(&swapped) {
        let c = corners(t);
        let mid = [(c[0][0] + c[1][0] + c[2][0]) / 3.0, (c[0][1] + c[1][1] + c[2][1]) / 3.0, 0.0];
        let n = [
            t.e1[1] * t.e2[2] - t.e1[2] * t.e2[1],
            t.e1[2] * t.e2[0] - t.e1[0] * t.e2[2],
            t.e1[0] * t.e2[1] - t.e1[1] * t.e2[0],
        ];
        let flat = n[0].abs() < 1e-6 && n[1].abs() < 1e-6;
        assert!(flat || n[0] * mid[0] + n[1] * mid[1] > 0.0, "a wall faces inward: {c:?}");
    }
    // Nothing at all when both ends are points.
    assert!(
        built(|pb| {
            pb.add_frustum_lean([0.0, 0.0], 0.0, 1.0, 0.0, 0.0, 8, true, true, WHITE, 0.5, 0.0);
            pb.add_tri([[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [0.0, 0.0, 1.0], WHITE, 0.5, 0.0);
        })
        .len()
            == 1
    );
}

#[test]
fn capsules_are_a_tube_closed_by_two_half_spheres() {
    for (p0, p1) in [
        ([0.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
        ([0.2, -0.1, 0.3], [1.0, 0.7, -0.4]),
        ([0.0; 3], [1.0, 0.0, 0.0]),
    ] {
        for (sides, rings) in [(3usize, 1usize), (6, 1), (8, 2), (12, 3)] {
            let tris = built(|pb| pb.add_capsule_lean(p0, p1, 0.1, sides, rings, WHITE, 0.5, 0.0));
            assert_eq!(tris.len(), 2 * sides + 2 * sides * (2 * rings - 1), "{sides} sides, {rings} rings");
            assert_closed(&tris, &format!("capsule {p0:?}..{p1:?} {sides}x{rings}"));
            // Every point is on the capsule: 0.1 from the segment (a faceted ring touches it).
            for p in tris.iter().flat_map(corners) {
                let d = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
                let len2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                let s =
                    (((p[0] - p0[0]) * d[0] + (p[1] - p0[1]) * d[1] + (p[2] - p0[2]) * d[2]) / len2).clamp(0.0, 1.0);
                let q = [p0[0] + d[0] * s, p0[1] + d[1] * s, p0[2] + d[2] * s];
                let dist = ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2)).sqrt();
                assert!((dist - 0.1).abs() < 1e-5, "{p:?} is {dist} from the axis");
            }
        }
    }
    // The tips reach exactly one radius past the end points.
    let (lo, hi) = bounds(&built(|pb| pb.add_capsule_lean([0.0; 3], [0.0, 0.0, 1.0], 0.1, 12, 3, WHITE, 0.5, 0.0)));
    assert!(near(lo, [-0.1, -0.1, -0.1], 1e-6) && near(hi, [0.1, 0.1, 1.1], 1e-6), "{lo:?}..{hi:?}");
    // Coincident end points give a sphere.
    let ball = built(|pb| pb.add_capsule_lean([0.0; 3], [0.0; 3], 0.1, 6, 1, WHITE, 0.5, 0.0));
    assert_eq!(ball.len(), 12);
    assert_closed(&ball, "capsule of no length");
    // A half sphere alone is open at its rim.
    let half = built(|pb| pb.add_hemisphere_lean([0.0; 3], [0.0, 0.0, 2.0], 0.5, 2, 8, WHITE, 0.5, 0.0));
    assert_eq!(half.len(), 8 * 3);
    let (lo, hi) = bounds(&half);
    assert!(near(lo, [-0.5, -0.5, 0.0], 1e-6) && near(hi, [0.5, 0.5, 0.5], 1e-6), "{lo:?}..{hi:?}");
}

#[test]
fn recipes_keep_their_default_outline() {
    // Default shapes are the size they were: only hidden and empty triangles are gone.
    let r = 0.2f32;
    let (lo, hi) = bounds(&recipe_tris("shape = \"sphere\"\nradius = 0.2"));
    assert!(near(lo, [-r, -r, -r], 1e-6) && near(hi, [r, r, r], 1e-6), "{lo:?}..{hi:?}");
    let (lo, hi) = bounds(&recipe_tris("shape = \"crystal\"\nradius = 0.16\nheight = 0.42"));
    assert!((lo[2], hi[2]) == (0.0, 0.42) && (hi[0] - 0.16).abs() < 1e-6, "{lo:?}..{hi:?}");
    let (lo, hi) = bounds(&recipe_tris("shape = \"capsule\"\nradius = 0.05\nheight = 0.45"));
    assert!(near(lo, [-0.05, -0.05, -0.05], 1e-6) && near(hi, [0.05, 0.05, 0.5], 1e-6), "{lo:?}..{hi:?}");
    let (lo, hi) = bounds(&recipe_tris("shape = \"cylinder\"\nradius = 0.18\nheight = 0.5\naxis = \"x\""));
    assert!(near(lo, [-0.25, -0.18, -0.18], 1e-6) && near(hi, [0.25, 0.18, 0.18], 1e-6), "{lo:?}..{hi:?}");
    // The rounded keys are written only when set.
    let mut recipe: MeshRecipe = toml::from_str("id = \"k\"\n[[parts]]\nshape = \"sphere\"\n").unwrap();
    let written = toml::to_string(&recipe).unwrap();
    assert!(!written.contains("rings") && !written.contains("caps"), "{written}");
    recipe.parts[0].rings = Some(3);
    recipe.parts[0].caps = Some(false);
    let back: MeshRecipe = toml::from_str(&toml::to_string(&recipe).unwrap()).unwrap();
    assert_eq!((back.parts[0].rings, back.parts[0].caps), (Some(3), Some(false)));
}

/// Triangle totals of the eight `manifold make mesh` templates before this change (measured on
/// the old primitives) and the most each may cost now.
#[test]
fn the_templates_got_lighter() {
    let before: &[(&str, usize)] = &[
        ("prop", 284),
        ("npc", 620),
        ("vehicle", 576),
        ("weapon", 124),
        ("tree", 86),
        ("crystal", 344),
        ("pillar", 464),
        ("creature", 428),
    ];
    for (template, old) in before {
        let recipe = mesh_recipe_from_template(&format!("lean_{template}"), template, "#8899aa", "#ffcc33", None, None)
            .unwrap_or_else(|e| panic!("{template}: {e}"));
        let now = recipe.compile().unwrap_or_else(|e| panic!("{template}: {e}")).rest_triangles().len();
        assert!(now < *old, "{template}: {now} triangles, {old} before");
    }
}
