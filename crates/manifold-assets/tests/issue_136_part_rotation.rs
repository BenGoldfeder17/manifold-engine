//! Issue 136: mesh recipe parts take a rotation (`rotation` Euler degrees or `rotation_quat`)
//! about a pivot.

use manifold_assets::math::oct_decode_snorm16;
use manifold_assets::{GpuMeshTri, MeshPartRecipe, MeshRecipe};

/// A recipe in authored units (`scale = 1`, `keep_origin`), so local coordinates are the recipe's.
fn recipe(parts: &str) -> MeshRecipe {
    let src = format!("id = \"turned\"\nscale = 1.0\nkeep_origin = true\n{parts}\n");
    toml::from_str(&src).unwrap_or_else(|e| panic!("recipe does not parse: {e}\n{src}"))
}

fn tris(parts: &str) -> Vec<GpuMeshTri> {
    recipe(parts).compile().unwrap_or_else(|e| panic!("recipe does not compile: {e}")).rest_triangles()
}

fn corners(t: &GpuMeshTri) -> [[f32; 3]; 3] {
    let add = |a: [f32; 3], b: [f32; 3]| [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
    [t.v0, add(t.v0, t.e1), add(t.v0, t.e2)]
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

fn assert_bounds(parts: &str, lo: [f32; 3], hi: [f32; 3]) {
    let (l, h) = bounds(&tris(parts));
    assert!(near(l, lo, 1e-5) && near(h, hi, 1e-5), "bounds {l:?}..{h:?}, expected {lo:?}..{hi:?}\n{parts}");
}

const CONE: &str = "[[parts]]\nshape = \"cone\"\npos = [0.0, 0.0, 0.0]\nradius = 0.2\nheight = 1.0\n";

#[test]
fn a_cone_can_point_along_any_axis() {
    // Upright by default.
    assert_bounds(CONE, [-0.2, -0.2, 0.0], [0.2, 0.2, 1.0]);
    // 90 degrees about Y takes +Z to +X: the apex is at (1, 0, 0), the base in the YZ plane.
    assert_bounds(&format!("{CONE}rotation = [0.0, 90.0, 0.0]\n"), [0.0, -0.2, -0.2], [1.0, 0.2, 0.2]);
    // -90 about X takes +Z to +Y.
    assert_bounds(&format!("{CONE}rotation = [-90.0, 0.0, 0.0]\n"), [-0.2, 0.0, -0.2], [0.2, 1.0, 0.2]);
    // X first, then Z about the fixed axes: +Z goes to -Y (90 about X), then to +X (90 about Z).
    assert_bounds(&format!("{CONE}rotation = [90.0, 0.0, 90.0]\n"), [0.0, -0.2, -0.2], [1.0, 0.2, 0.2]);
    // Upside down: the apex points at -Z from the anchor.
    assert_bounds(&format!("{CONE}rotation = [180.0, 0.0, 0.0]\n"), [-0.2, -0.2, -1.0], [0.2, 0.2, 0.0]);
    // A tilt: the apex is at (sin 30, 0, cos 30).
    let t = tris(&format!("{CONE}rotation = [0.0, 30.0, 0.0]\n"));
    let apex = t.iter().flat_map(corners).fold([0.0f32; 3], |a, p| if p[0] > a[0] { p } else { a });
    assert!(near(apex, [0.5, 0.0, 0.866_025_4], 1e-5), "{apex:?}");
}

#[test]
fn boxes_turn_about_their_anchor_or_centre() {
    let s2 = std::f32::consts::SQRT_2;
    // pos + size: the anchor is the bottom centre.
    let by_size = "[[parts]]\nshape = \"box\"\npos = [2.0, 0.0, 0.0]\nsize = [1.0, 1.0, 1.0]\n";
    assert_bounds(by_size, [1.5, -0.5, 0.0], [2.5, 0.5, 1.0]);
    assert_bounds(
        &format!("{by_size}rotation = [0.0, 0.0, 45.0]\n"),
        [2.0 - s2 / 2.0, -s2 / 2.0, 0.0],
        [2.0 + s2 / 2.0, s2 / 2.0, 1.0],
    );
    // pos + pos2 and min/max: the box turns about its centre.
    let by_corners = "[[parts]]\nshape = \"box\"\npos = [1.0, 1.0, 0.0]\npos2 = [3.0, 2.0, 1.0]\n";
    assert_bounds(&format!("{by_corners}rotation = [0.0, 0.0, 90.0]\n"), [1.5, 0.5, 0.0], [2.5, 2.5, 1.0]);
    let by_minmax = "[[parts]]\nshape = \"box\"\nmin = [1.0, 1.0, 0.0]\nmax = [3.0, 2.0, 1.0]\n";
    assert_bounds(&format!("{by_minmax}rotation = [0.0, 0.0, 90.0]\n"), [1.5, 0.5, 0.0], [2.5, 2.5, 1.0]);
    // An explicit pivot: half a turn about the origin mirrors the box through the Z axis.
    assert_bounds(
        &format!("{by_corners}rotation = [0.0, 0.0, 180.0]\npivot = [0.0, 0.0, 0.0]\n"),
        [-3.0, -2.0, 0.0],
        [-1.0, -1.0, 1.0],
    );
    // A slanted roof slab: tilted 30 degrees about Y, hinged at its low edge.
    assert_bounds(
        "[[parts]]\nshape = \"box\"\nmin = [0.0, 0.0, 0.0]\nmax = [2.0, 1.0, 0.1]\nrotation = [0.0, -30.0, 0.0]\npivot = [0.0, 0.0, 0.0]\n",
        [-0.05, 0.0, 0.0],
        [3f32.sqrt(), 1.0, 1.0 + 0.1 * 0.866_025_4],
    );
}

#[test]
fn no_turn_leaves_the_part_exactly_as_it_was() {
    for shape in [
        "box", "cylinder", "cone", "frustum", "sphere", "torus", "crystal", "pyramid", "capsule",
    ] {
        let base = format!("[[parts]]\nshape = \"{shape}\"\npos = [0.3, -0.2, 0.1]\n");
        let plain = tris(&base);
        assert_eq!(plain, tris(&format!("{base}rotation = [0.0, 0.0, 0.0]\n")), "{shape}");
        assert_eq!(plain, tris(&format!("{base}rotation_quat = [0.0, 0.0, 0.0, 2.0]\n")), "{shape}");
        assert_eq!(plain, tris(&format!("{base}pivot = [5.0, 5.0, 5.0]\n")), "{shape}: a pivot alone does nothing");
        assert_ne!(plain, tris(&format!("{base}rotation = [0.0, 40.0, 0.0]\npivot = [1.0, 0.0, 0.0]\n")), "{shape}");
    }
}

#[test]
fn euler_and_quaternion_give_the_same_turn() {
    let h = std::f32::consts::FRAC_1_SQRT_2;
    // 90 degrees about Y as a quaternion (not normalised on purpose).
    let a = tris(&format!("{CONE}rotation = [0.0, 90.0, 0.0]\n"));
    let b = tris(&format!("{CONE}rotation_quat = [0.0, {}, 0.0, {}]\n", 2.0 * h, 2.0 * h));
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(&b) {
        for (p, q) in corners(x).iter().zip(corners(y)) {
            assert!(near(*p, q, 1e-5), "{p:?} vs {q:?}");
        }
    }
}

#[test]
fn normals_turn_with_the_part() {
    let turned = tris("[[parts]]\nshape = \"box\"\nsize = [1.0, 1.0, 1.0]\nrotation = [0.0, 0.0, 45.0]\n");
    let h = std::f32::consts::FRAC_1_SQRT_2;
    let mut seen = [false; 6];
    let expected = [
        [h, h, 0.0],
        [-h, -h, 0.0],
        [-h, h, 0.0],
        [h, -h, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ];
    for t in &turned {
        let n = oct_decode_snorm16(t.normals[0]);
        // The stored normal is the face's own.
        let c = [
            t.e1[1] * t.e2[2] - t.e1[2] * t.e2[1],
            t.e1[2] * t.e2[0] - t.e1[0] * t.e2[2],
            t.e1[0] * t.e2[1] - t.e1[1] * t.e2[0],
        ];
        let l = (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt();
        assert!(near(n, [c[0] / l, c[1] / l, c[2] / l], 2e-4), "normal {n:?} is not the face normal");
        let k = expected.iter().position(|e| near(n, *e, 2e-4)).unwrap_or_else(|| panic!("unexpected normal {n:?}"));
        seen[k] = true;
    }
    assert_eq!(seen, [true; 6]);
}

#[test]
fn rotation_composes_with_a_cylinder_axis_and_with_the_node() {
    let cyl = "[[parts]]\nshape = \"cylinder\"\npos = [0.0, 0.0, 1.0]\nradius = 0.1\nheight = 2.0\n";
    assert_bounds(&format!("{cyl}axis = \"x\"\n"), [-1.0, -0.1, 0.9], [1.0, 0.1, 1.1]);
    assert_bounds(&format!("{cyl}axis = \"y\"\n"), [-0.1, -1.0, 0.9], [0.1, 1.0, 1.1]);
    // The axis is applied first, the rotation after it, about the cylinder's centre.
    assert_bounds(&format!("{cyl}axis = \"x\"\nrotation = [0.0, 0.0, 90.0]\n"), [-0.1, -1.0, 0.9], [0.1, 1.0, 1.1]);
    assert_bounds(&format!("{cyl}axis = \"y\"\nrotation = [90.0, 0.0, 0.0]\n"), [-0.1, -0.1, 0.0], [0.1, 0.1, 2.0]);
    // The part turns in its node's space: the node's position is added afterwards.
    let on_node = format!(
        "[[nodes]]\nname = \"arm\"\nposition = [5.0, 0.0, 0.0]\n{CONE}node = \"arm\"\nrotation = [0.0, 90.0, 0.0]\n"
    );
    assert_bounds(&on_node, [5.0, -0.2, -0.2], [6.0, 0.2, 0.2]);
    // Capsules and tori turn too.
    assert_bounds(
        "[[parts]]\nshape = \"torus\"\nradius = 1.0\nradius_top = 0.1\nrotation = [90.0, 0.0, 0.0]\n",
        [-1.1, -0.1, -1.1],
        [1.1, 0.1, 1.1],
    );
    assert_bounds(
        "[[parts]]\nshape = \"capsule\"\npos = [0.0, 0.0, 0.0]\npos2 = [0.0, 0.0, 1.0]\nradius = 0.1\nrotation = [0.0, 90.0, 0.0]\n",
        [-0.1, -0.1, -0.1],
        [1.1, 0.1, 0.1],
    );
}

#[test]
fn bad_rotations_are_errors_that_name_the_part() {
    let err = |extra: &str| recipe(&format!("{CONE}{extra}\n")).compile().unwrap_err();
    let both = err("rotation = [0.0, 90.0, 0.0]\nrotation_quat = [0.0, 0.0, 0.0, 1.0]");
    assert!(both.contains("part #0") && both.contains("rotation_quat") && both.contains("both"), "{both}");
    let zero = err("rotation_quat = [0.0, 0.0, 0.0, 0.0]");
    assert!(zero.contains("part #0") && zero.contains("zero quaternion"), "{zero}");
    let nan = err("rotation = [0.0, nan, 0.0]");
    assert!(nan.contains("part #0") && nan.contains("rotation") && nan.contains("finite"), "{nan}");
    let inf = err("rotation_quat = [inf, 0.0, 0.0, 1.0]");
    assert!(inf.contains("part #0") && inf.contains("finite"), "{inf}");
    let pivot = err("rotation = [0.0, 90.0, 0.0]\npivot = [0.0, nan, 0.0]");
    assert!(pivot.contains("part #0") && pivot.contains("pivot"), "{pivot}");
}

#[test]
fn the_keys_round_trip_through_toml_and_are_left_out_when_unset() {
    let plain = recipe(CONE);
    let written = toml::to_string(&plain).unwrap();
    for key in ["rotation", "rotation_quat", "pivot"] {
        assert!(!written.contains(key), "an unset `{key}` is written:\n{written}");
    }
    let turned = recipe(&format!("{CONE}rotation = [10.0, 20.0, 30.0]\npivot = [0.0, 0.0, 0.5]\n"));
    let written = toml::to_string(&turned).unwrap();
    let back: MeshRecipe = toml::from_str(&written).unwrap();
    assert_eq!(back.parts[0].rotation, Some([10.0, 20.0, 30.0]));
    assert_eq!(back.parts[0].pivot, Some([0.0, 0.0, 0.5]));
    assert_eq!(back.compile().unwrap().rest_triangles(), turned.compile().unwrap().rest_triangles());

    // Code builds a part from the default, so new fields do not break it.
    let part = MeshPartRecipe {
        shape: "cone".into(),
        radius: Some(0.2),
        height: Some(1.0),
        rotation: Some([0.0, 90.0, 0.0]),
        ..MeshPartRecipe::default()
    };
    let d = MeshPartRecipe::default();
    assert_eq!((d.shape.as_str(), d.node.as_str(), d.axis.as_str(), d.color.as_str()), ("box", "root", "z", "#cbd5e1"));
    assert!((d.roughness - 0.45).abs() < 1e-6 && d.rotation.is_none() && d.pivot.is_none() && !d.smooth);
    let built = MeshRecipe {
        id: "code".into(),
        scale: Some(1.0),
        keep_origin: true,
        parts: vec![part],
        ..MeshRecipe::default()
    };
    let (lo, hi) = bounds(&built.compile().unwrap().rest_triangles());
    assert!(near(lo, [0.0, -0.2, -0.2], 1e-5) && near(hi, [1.0, 0.2, 0.2], 1e-5));

    // The schema names the keys and still parses.
    let schema = manifold_assets::asset_schema_example("mesh");
    for key in ["rotation = ", "rotation_quat", "pivot"] {
        assert!(schema.contains(key), "schema does not mention `{key}`");
    }
    let parsed: MeshRecipe = toml::from_str(schema).expect("schema example parses as a recipe");
    assert!(parsed.parts.iter().any(|p| p.rotation.is_some()), "the schema example shows a rotated part");
}

#[test]
fn wires_and_lines_turn_about_their_first_point() {
    for shape in ["wire", "line"] {
        let part =
            format!("[[parts]]\nshape = \"{shape}\"\npoints = [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]]\nradius = 0.01\n");
        let (lo, hi) = bounds(&tris(&part));
        assert!(hi[2] > 0.99 && hi[0] < 0.1 && lo[0] > -0.1, "{shape} upright: {lo:?}..{hi:?}");
        // 90 degrees about Y takes +Z to +X.
        let (lo, hi) = bounds(&tris(&format!("{part}rotation = [0.0, 90.0, 0.0]\n")));
        assert!(hi[0] > 0.99 && hi[2] < 0.1 && lo[2] > -0.1, "{shape} turned onto +X: {lo:?}..{hi:?}");
    }
}

#[test]
fn a_wire_or_line_point_that_is_not_finite_is_an_error() {
    for shape in ["wire", "line"] {
        let r = recipe(&format!("[[parts]]\nshape = \"{shape}\"\npoints = [[0.0, 0.0, 0.0], [0.0, 0.0, nan]]\n"));
        let err = r.compile().err().unwrap_or_else(|| panic!("{shape} with a NaN point compiled"));
        assert!(err.contains("points[1]"), "{shape}: {err}");
    }
}
