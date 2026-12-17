//! Issue 137 follow-up: a part size that cannot build a shape is an error naming the part and
//! the key, for every shape alike (a zero-radius sphere used to compile to zero-area triangles).

use manifold_assets::{MeshPartRecipe, MeshRecipe};

const SHAPES: [&str; 9] = [
    "box", "cylinder", "cone", "frustum", "sphere", "torus", "crystal", "pyramid", "capsule",
];

fn compile(part: &str) -> Result<usize, String> {
    let src = format!("id = \"n\"\nscale = 1.0\n[[parts]]\nshape = \"box\"\n[[parts]]\n{part}\n");
    let r: MeshRecipe = toml::from_str(&src).unwrap_or_else(|e| panic!("recipe does not parse: {e}\n{src}"));
    r.compile().map(|m| m.rest_triangles().len())
}

fn err(part: &str) -> String {
    match compile(part) {
        Ok(n) => panic!("an error was expected, got {n} triangles:\n{part}"),
        Err(e) => e,
    }
}

#[test]
fn radius_and_height_must_be_positive_for_every_shape() {
    for shape in SHAPES {
        for bad in ["0.0", "-0.2", "nan", "inf"] {
            let e = err(&format!("shape = \"{shape}\"\nradius = {bad}"));
            assert!(e.contains("part #1") && e.contains("radius") && e.contains("positive"), "{shape} {bad}: {e}");
            let e = err(&format!("shape = \"{shape}\"\nheight = {bad}"));
            assert!(e.contains("part #1") && e.contains("height") && e.contains("positive"), "{shape} {bad}: {e}");
        }
        // The defaults and ordinary values still build.
        assert!(compile(&format!("shape = \"{shape}\"")).unwrap() > 12, "{shape}");
        assert!(compile(&format!("shape = \"{shape}\"\nradius = 0.2\nheight = 0.3")).unwrap() > 12, "{shape}");
    }
}

#[test]
fn radius_top_rules() {
    // A frustum may close to a point; a torus tube may not vanish.
    assert_eq!(compile("shape = \"frustum\"\nradius_top = 0.0").unwrap(), 12 + 12 + 10);
    let e = err("shape = \"frustum\"\nradius_top = -0.1");
    assert!(e.contains("part #1") && e.contains("radius_top") && e.contains("0 or more"), "{e}");
    let e = err("shape = \"torus\"\nradius_top = 0.0");
    assert!(e.contains("radius_top") && e.contains("tube radius"), "{e}");
    let e = err("shape = \"torus\"\nradius_top = nan");
    assert!(e.contains("radius_top"), "{e}");
}

#[test]
fn coordinates_and_surface_values_must_be_finite() {
    for (key, value) in [
        ("pos", "[0.0, nan, 0.0]"),
        ("pos2", "[inf, 0.0, 0.0]"),
        ("min", "[0.0, 0.0, nan]"),
        ("max", "[0.0, -inf, 0.0]"),
        ("size", "[nan, 0.1, 0.1]"),
        ("roughness", "nan"),
        ("metallic", "inf"),
        ("emissive", "nan"),
    ] {
        let e = err(&format!("shape = \"box\"\n{key} = {value}"));
        assert!(e.contains("part #1") && e.contains(key) && e.contains("finite"), "{key}: {e}");
    }
}

#[test]
fn size_components_that_are_not_positive_still_mean_the_default() {
    // `size` is lenient by contract: zero or negative entries fall back to the shape's default.
    let with_default = compile("shape = \"sphere\"").unwrap();
    assert_eq!(compile("shape = \"sphere\"\nsize = [0.0, 0.0, 0.0]").unwrap(), with_default);
    assert_eq!(compile("shape = \"sphere\"\nsize = [-1.0, 0.0, 0.0]").unwrap(), with_default);
}

#[test]
fn the_check_applies_to_recipes_built_in_code() {
    let r = MeshRecipe {
        id: "code".into(),
        parts: vec![MeshPartRecipe { shape: "sphere".into(), radius: Some(0.0), ..Default::default() }],
        ..MeshRecipe::default()
    };
    let e = r.compile().expect_err("a zero radius is an error");
    assert!(e.contains("part #0") && e.contains("radius = 0"), "{e}");
}

fn box_tris(part: &str) -> Vec<manifold_assets::GpuMeshTri> {
    let src = format!("id = \"b\"\nscale = 1.0\nkeep_origin = true\n[[parts]]\n{part}\n");
    let r: MeshRecipe = toml::from_str(&src).unwrap_or_else(|e| panic!("recipe does not parse: {e}\n{src}"));
    r.compile().unwrap_or_else(|e| panic!("{e}\n{src}")).rest_triangles()
}

/// Every triangle of `tris` faces away from the centre of the box from `lo` to `hi`.
fn faces_out(tris: &[manifold_assets::GpuMeshTri], lo: [f32; 3], hi: [f32; 3]) -> bool {
    let c = [0, 1, 2].map(|a| 0.5 * (lo[a] + hi[a]));
    tris.iter().all(|t| {
        let n = [
            t.e1[1] * t.e2[2] - t.e1[2] * t.e2[1],
            t.e1[2] * t.e2[0] - t.e1[0] * t.e2[2],
            t.e1[0] * t.e2[1] - t.e1[1] * t.e2[0],
        ];
        let o = [0, 1, 2].map(|a| t.v0[a] + (t.e1[a] + t.e2[a]) / 3.0 - c[a]);
        n[0] * o[0] + n[1] * o[1] + n[2] * o[2] > 0.0
    })
}

#[test]
fn a_box_given_by_its_corners_faces_out_in_either_order() {
    let (lo, hi) = ([0.0, 0.0, 0.0], [0.4, 0.3, 0.2]);
    let sorted = box_tris("min = [0.0, 0.0, 0.0]\nmax = [0.4, 0.3, 0.2]");
    assert_eq!(sorted.len(), 12);
    assert!(faces_out(&sorted, lo, hi));
    // `max` below `min` on one or every axis used to give an inside-out box.
    for (mn, mx) in [("[0.4, 0.3, 0.2]", "[0.0, 0.0, 0.0]"), ("[0.4, 0.0, 0.0]", "[0.0, 0.3, 0.2]")] {
        let swapped = box_tris(&format!("min = {mn}\nmax = {mx}"));
        assert!(faces_out(&swapped, lo, hi), "min {mn} max {mx}");
        let bits = |t: &[manifold_assets::GpuMeshTri]| -> Vec<[u32; 9]> {
            t.iter()
                .map(|t| {
                    let mut k = [0u32; 9];
                    for a in 0..3 {
                        k[a] = t.v0[a].to_bits();
                        k[3 + a] = t.e1[a].to_bits();
                        k[6 + a] = t.e2[a].to_bits();
                    }
                    k
                })
                .collect()
        };
        assert_eq!(bits(&swapped), bits(&sorted), "min {mn} max {mx}: not the same box");
    }
    // pos + pos2 in either order is the same box too.
    assert!(faces_out(&box_tris("pos = [0.4, 0.3, 0.2]\npos2 = [0.0, 0.0, 0.0]"), lo, hi));
    // A flat box is a two-sided plane and still builds.
    assert_eq!(box_tris("min = [0.0, 0.0, 0.1]\nmax = [0.4, 0.3, 0.1]").len(), 12);
}

#[test]
fn a_box_without_surface_is_an_error() {
    for part in [
        "min = [0.1, 0.1, 0.1]\nmax = [0.1, 0.1, 0.1]",
        "min = [0.0, 0.1, 0.1]\nmax = [0.5, 0.1, 0.1]",
        "pos = [0.2, 0.2, 0.0]\npos2 = [0.2, 0.2, 0.0]",
        "pos = [0.2, 0.2, 0.0]\npos2 = [0.2, 0.2, 0.6]",
    ] {
        let e = err(&format!("shape = \"box\"\n{part}"));
        assert!(e.contains("part #1") && e.contains("box") && e.contains("no surface"), "{part}: {e}");
    }
}
