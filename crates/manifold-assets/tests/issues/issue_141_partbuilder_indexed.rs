//! Issue 141: `PartBuilder` takes indexed vertices with per-vertex normals, smooths what it has
//! built, and shades its curved primitives smoothly on request.

use manifold_assets::math::{QUAT_IDENTITY, mat4_from_trs, oct_decode_snorm16, quat_from_axis_angle};
use manifold_assets::{
    CoordSpace, GpuMeshTri, MeshAsset, MeshImportOptions, MeshNode, MeshPart, MeshRecipe, PartBuilder,
    load_gltf_bytes_with_options,
};

const WHITE: [f32; 4] = [1.0; 4];

fn asset(part: MeshPart) -> MeshAsset {
    MeshAsset::finish_full_with_options(
        "pb_test",
        "test",
        "",
        CoordSpace::ManifoldZUp,
        vec![MeshNode::from_trs("root", None, [0.0; 3], QUAT_IDENTITY, [1.0; 3])],
        vec![part],
        Vec::new(),
        Vec::new(),
        MeshImportOptions::scale(1.0).keep_origin(),
    )
}

fn corners(t: &GpuMeshTri) -> [[f32; 3]; 3] {
    let add = |a: [f32; 3], b: [f32; 3]| [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
    [t.v0, add(t.v0, t.e1), add(t.v0, t.e2)]
}

fn normals(t: &GpuMeshTri) -> [[f32; 3]; 3] {
    t.normals.map(oct_decode_snorm16)
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn unit(v: [f32; 3]) -> [f32; 3] {
    let l = dot(v, v).sqrt();
    [v[0] / l, v[1] / l, v[2] / l]
}

fn face_normal(t: &GpuMeshTri) -> [f32; 3] {
    unit([
        t.e1[1] * t.e2[2] - t.e1[2] * t.e2[1],
        t.e1[2] * t.e2[0] - t.e1[0] * t.e2[2],
        t.e1[0] * t.e2[1] - t.e1[1] * t.e2[0],
    ])
}

#[test]
fn an_indexed_quad_shares_its_vertices() {
    let mut pb = PartBuilder::new(0);
    let up = [0.0, 0.0, 1.0];
    let ids: Vec<u32> = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
        .iter()
        .map(|uv: &[f32; 2]| pb.add_vertex([uv[0], uv[1], 0.0], up, *uv, WHITE))
        .collect();
    assert_eq!(ids, [0, 1, 2, 3]);
    pb.add_indexed_tri([0, 1, 2], WHITE, 0.5, 0.0).unwrap();
    pb.add_indexed_tri([0, 2, 3], WHITE, 0.5, 0.0).unwrap();
    assert_eq!((pb.vertex_count(), pb.tri_count()), (4, 2));

    // An index that is not a vertex is an error and adds nothing.
    let err = pb.add_indexed_tri([0, 1, 4], WHITE, 0.5, 0.0).unwrap_err();
    assert!(err.contains('4') && err.contains("4 vertices"), "{err}");
    assert_eq!((pb.vertex_count(), pb.tri_count()), (4, 2));

    let part = pb.finish();
    assert_eq!((part.vertices.len(), part.tris.len()), (4, 2));
    assert_eq!(part.tris[1].indices, [0, 2, 3]);
    let m = asset(part);
    let tris = m.rest_triangles();
    assert_eq!(tris.len(), 2);
    assert_eq!(corners(&tris[1]), [[0.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]]);
    assert_eq!([tris[1].uv01[2], tris[1].uv01[3]], [1.0, 1.0]);
}

#[test]
fn per_vertex_normals_reach_the_posed_triangles() {
    let mut pb = PartBuilder::new(0);
    let n = [unit([-1.0, 0.0, 1.0]), unit([1.0, 0.0, 1.0]), unit([0.0, 1.0, 1.0])];
    pb.add_tri_smooth([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], n, [[0.0; 2]; 3], WHITE, 0.5, 0.0);
    let m = asset(pb.finish());
    let got = normals(&m.rest_triangles()[0]);
    for k in 0..3 {
        assert!(dot(got[k], n[k]) > 0.9999, "corner {k}: {:?} vs {:?}", got[k], n[k]);
    }
    assert!(dot(got[0], got[1]) < 0.5);
}

#[test]
fn a_smooth_sphere_has_radial_normals_and_a_default_one_is_faceted() {
    let build = |smooth: bool, lean: bool| {
        let mut pb = PartBuilder::new(0);
        pb.set_smooth(smooth);
        assert_eq!(pb.is_smooth(), smooth);
        if lean {
            pb.add_sphere_lean([0.0; 3], 0.5, 8, 12, WHITE, 0.5, 0.0);
        } else {
            pb.add_uv_sphere([0.0; 3], 0.5, 8, 12, WHITE, 0.5, 0.0);
        }
        asset(pb.finish()).rest_triangles()
    };
    for lean in [false, true] {
        let flat = build(false, lean);
        let smooth = build(true, lean);
        assert_eq!(flat.len(), smooth.len());
        let mut distinct = 0;
        for (f, s) in flat.iter().zip(&smooth) {
            // Same geometry, other normals.
            assert_eq!((f.v0, f.e1, f.e2), (s.v0, s.e1, s.e2));
            assert!(f.normals[0] == f.normals[1] && f.normals[1] == f.normals[2], "default spheres are flat-shaded");
            let ns = normals(s);
            for (p, n) in corners(s).iter().zip(ns) {
                assert!(dot(unit(*p), n) > 0.9995, "normal {n:?} at {p:?} is not radial");
            }
            distinct += (s.normals[0] != s.normals[1] || s.normals[1] != s.normals[2]) as usize;
        }
        assert!(distinct * 10 >= smooth.len() * 9, "lean={lean}: only {distinct} of {} smooth", smooth.len());
    }
}

#[test]
fn smooth_cylinder_sides_are_round_and_caps_stay_flat() {
    for lean in [false, true] {
        let mut pb = PartBuilder::new(0);
        pb.set_smooth(true);
        if lean {
            pb.add_frustum_lean([0.0, 0.0], 0.0, 1.0, 0.5, 0.5, 12, true, true, WHITE, 0.5, 0.0);
        } else {
            pb.add_frustum_z([0.0, 0.0], 0.0, 1.0, 0.5, 0.5, 12, WHITE, 0.5, 0.0);
        }
        for t in asset(pb.finish()).rest_triangles() {
            let face = face_normal(&t);
            for (p, n) in corners(&t).iter().zip(normals(&t)) {
                if face[2].abs() > 0.99 {
                    assert!(dot(n, face) > 0.9999, "cap normals stay flat");
                } else {
                    assert!(dot(n, unit([p[0], p[1], 0.0])) > 0.9995, "side normal {n:?} at {p:?}");
                }
            }
        }
    }
}

#[test]
fn smooth_normals_respects_the_crease_angle_and_shares_vertices() {
    let cube = || {
        let mut pb = PartBuilder::new(0);
        pb.add_box([-1.0; 3], [1.0; 3], WHITE, 0.5, 0.0);
        pb
    };
    assert_eq!(cube().vertex_count(), 36);

    // 30 degrees: the faces of a box meet at 90, so every face stays flat.
    let mut sharp = cube();
    sharp.smooth_normals(30f32.to_radians());
    let part = sharp.finish();
    assert_eq!(part.tris.len(), 12);
    for t in asset(part).rest_triangles() {
        let face = face_normal(&t);
        assert!(normals(&t).iter().all(|n| dot(*n, face) > 0.9999));
    }

    // 180 degrees: every corner gets the average of its three faces. Corners of different faces
    // that agree in texture coordinate become one vertex (the others differ only in `uv`).
    let mut round = cube();
    round.smooth_normals(std::f32::consts::PI);
    let part = round.finish();
    assert_eq!(part.tris.len(), 12);
    assert!(part.vertices.len() <= 24, "{} vertices", part.vertices.len());
    for v in &part.vertices {
        assert!(dot(unit(v.pos), v.normal) > 0.9999, "{:?} at {:?}", v.normal, v.pos);
    }
    for t in asset(part).rest_triangles() {
        for (p, n) in corners(&t).iter().zip(normals(&t)) {
            assert!(dot(unit(*p), n) > 0.9995, "corner normal {n:?} at {p:?} is not the diagonal");
        }
    }

    // A flat-shaded sphere becomes a smooth one.
    let mut pb = PartBuilder::new(0);
    pb.add_uv_sphere([0.0; 3], 0.5, 8, 12, WHITE, 0.5, 0.0);
    let before = pb.vertex_count();
    pb.smooth_normals(0.9);
    assert!(pb.vertex_count() < before / 3, "{} of {before} vertices left", pb.vertex_count());
    // The empty triangles at the poles of `add_uv_sphere` take the normals of their points too.
    for t in asset(pb.finish()).rest_triangles() {
        for (p, n) in corners(&t).iter().zip(normals(&t)) {
            assert!(dot(unit(*p), n) > 0.95, "normal {n:?} at {p:?}");
        }
    }
}

#[test]
fn weld_vertices_merges_identical_corners_only() {
    let build = |weld: bool| {
        let mut pb = PartBuilder::new(0);
        pb.add_box([0.0; 3], [1.0; 3], WHITE, 0.5, 0.0);
        let removed = if weld { pb.weld_vertices() } else { 0 };
        let again = if weld { pb.weld_vertices() } else { 0 };
        (removed, again, pb.vertex_count(), asset(pb.finish()).rest_triangles())
    };
    let (_, _, plain_count, plain) = build(false);
    let (removed, again, welded_count, welded) = build(true);
    assert_eq!(plain_count, 36);
    assert_eq!((removed, again, welded_count), (12, 0, 24), "each face's two triangles share two corners");
    assert_eq!(plain, welded, "welding does not change what is drawn");
}

#[test]
fn add_indexed_mesh_computes_smooth_normals_and_checks_its_input() {
    // An open pyramid: four faces around an apex.
    let positions = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
    ];
    let indices = [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]];
    let mut pb = PartBuilder::new(0);
    pb.add_indexed_mesh(&positions, None, None, &indices, WHITE, 0.5, 0.0).unwrap();
    assert_eq!((pb.vertex_count(), pb.tri_count()), (5, 4));
    let tris = asset(pb.finish()).rest_triangles();
    // The apex normal is the average of four symmetric faces: straight up.
    for t in &tris {
        assert!(dot(normals(t)[2], [0.0, 0.0, 1.0]) > 0.9999);
        assert!(dot(normals(t)[0], normals(t)[1]) < 0.9, "rim normals differ along an edge");
    }

    // Given normals and uvs are used as they are.
    let mut pb = PartBuilder::new(0);
    let up = [[0.0, 0.0, 1.0]; 5];
    let uvs = [[0.25, 0.75]; 5];
    pb.add_indexed_mesh(&positions, Some(&up), Some(&uvs), &indices, WHITE, 0.5, 0.0).unwrap();
    let part = pb.finish();
    assert!(part.vertices.iter().all(|v| v.normal == [0.0, 0.0, 1.0] && v.uv == [0.25, 0.75]));

    // Bad input is an error and adds nothing.
    let mut pb = PartBuilder::new(0);
    assert!(pb.add_indexed_mesh(&positions, Some(&up[..4]), None, &indices, WHITE, 0.5, 0.0).is_err());
    assert!(pb.add_indexed_mesh(&positions, None, Some(&uvs[..2]), &indices, WHITE, 0.5, 0.0).is_err());
    let err = pb.add_indexed_mesh(&positions, None, None, &[[0, 1, 2], [0, 1, 5]], WHITE, 0.5, 0.0).unwrap_err();
    assert!(err.contains("triangle 1") && err.contains('5'), "{err}");
    assert_eq!((pb.vertex_count(), pb.tri_count()), (0, 0));
}

#[test]
fn the_builder_transform_moves_vertices_and_turns_normals() {
    let mut pb = PartBuilder::new(0);
    assert!(pb.transform().is_none());
    // A quarter turn about Z around the point (1, 0, 0).
    pb.set_rotation_about([1.0, 0.0, 0.0], quat_from_axis_angle([0.0, 0.0, 1.0], std::f32::consts::FRAC_PI_2));
    let i = pb.add_vertex([2.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0; 2], WHITE);
    pb.add_tri([[2.0, 0.0, 0.0], [2.0, 0.0, 1.0], [2.0, 1.0, 0.0]], [1.0, 0.0, 0.0], WHITE, 0.5, 0.0);
    pb.clear_transform();
    let j = pb.add_vertex([2.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0; 2], WHITE);
    let part = pb.finish();
    let near = |a: [f32; 3], b: [f32; 3]| (0..3).all(|k| (a[k] - b[k]).abs() < 1e-6);
    assert!(near(part.vertices[i as usize].pos, [1.0, 1.0, 0.0]), "{:?}", part.vertices[i as usize].pos);
    assert!(near(part.vertices[i as usize].normal, [0.0, 1.0, 0.0]));
    assert!(near(part.vertices[1].normal, [0.0, 1.0, 0.0]), "flat triangles turn their normal too");
    assert_eq!(part.vertices[j as usize].pos, [2.0, 0.0, 0.0]);

    // A non-uniform scale keeps normals perpendicular, and a mirror keeps triangles facing out.
    let mut pb = PartBuilder::new(0);
    pb.set_transform(Some(mat4_from_trs([0.0; 3], QUAT_IDENTITY, [-1.0, 1.0, 3.0])));
    pb.add_box([1.0, 0.0, 0.0], [2.0, 1.0, 1.0], WHITE, 0.5, 0.0);
    for t in asset(pb.finish()).rest_triangles() {
        let c = corners(&t);
        assert!(c.iter().all(|p| (-2.0..=-1.0).contains(&p[0]) && (0.0..=3.0).contains(&p[2])));
        let face = face_normal(&t);
        assert!(normals(&t).iter().all(|n| dot(*n, face) > 0.9999), "winding and normals agree after a mirror");
        let centre = [-1.5, 0.5, 1.5];
        let out = [c[0][0] - centre[0], c[0][1] - centre[1], c[0][2] - centre[2]];
        assert!(dot(face, out) > 0.0, "faces point outward");
    }
}

#[test]
fn a_smooth_mesh_survives_the_glb_round_trip() {
    let mut pb = PartBuilder::new(0);
    pb.set_smooth(true);
    pb.add_sphere_lean([0.0, 0.0, 0.5], 0.5, 6, 10, WHITE, 0.5, 0.0);
    pb.weld_vertices();
    let m = asset(pb.finish());
    let back = load_gltf_bytes_with_options("pb_test", &m.export_glb_bytes(), &m.import).unwrap();
    let (a, b) = (m.rest_triangles(), back.rest_triangles());
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(&b) {
        for (p, q) in corners(x).iter().zip(corners(y)) {
            assert!((0..3).all(|k| (p[k] - q[k]).abs() < 1e-5), "{p:?} vs {q:?}");
        }
        for (n, o) in normals(x).iter().zip(normals(y)) {
            assert!(dot(*n, o) > 0.9995, "{n:?} vs {o:?}");
        }
    }
}

#[test]
fn a_recipe_part_can_be_smooth() {
    let recipe = |extra: &str| -> MeshAsset {
        let src = format!(
            "id = \"smooth_ball\"\nscale = 1.0\nkeep_origin = true\n[[parts]]\nshape = \"sphere\"\nradius = 0.5\n{extra}\n"
        );
        toml::from_str::<MeshRecipe>(&src).unwrap().compile().unwrap()
    };
    let (flat, smooth) = (recipe(""), recipe("smooth = true"));
    let (a, b) = (flat.rest_triangles(), smooth.rest_triangles());
    assert_eq!(a.len(), b.len());
    for (f, s) in a.iter().zip(&b) {
        assert_eq!((f.v0, f.e1, f.e2), (s.v0, s.e1, s.e2), "only the normals differ");
        assert!(f.normals[0] == f.normals[1] && f.normals[1] == f.normals[2]);
        assert!(s.normals[0] != s.normals[1] || s.normals[1] != s.normals[2]);
        for (p, n) in corners(s).iter().zip(normals(s)) {
            assert!(dot(unit(*p), n) > 0.9995);
        }
    }
    // A smooth part shares its vertices; a faceted one keeps three per triangle.
    let verts = |m: &MeshAsset| m.parts.iter().map(|p| p.vertices.len()).sum::<usize>();
    assert_eq!(verts(&flat), a.len() * 3);
    assert!(verts(&smooth) < a.len(), "{} vertices for {} triangles", verts(&smooth), a.len());

    // The key is written only when set.
    let mut r: MeshRecipe = toml::from_str("id = \"s\"\n[[parts]]\nshape = \"sphere\"\n").unwrap();
    assert!(!toml::to_string(&r).unwrap().contains("smooth"));
    r.parts[0].smooth = true;
    assert!(toml::to_string(&r).unwrap().contains("smooth = true"));
}

/// `smooth = true` shades the curved surfaces; crystals and pyramids stay faceted, as the
/// recipe documentation says.
#[test]
fn smooth_leaves_crystals_and_pyramids_faceted() {
    let recipe = |extra: &str| -> MeshAsset {
        let src = format!("id = \"facets\"\nscale = 1.0\nkeep_origin = true\n[[parts]]\n{extra}\nsmooth = true\n");
        toml::from_str::<MeshRecipe>(&src).unwrap().compile().unwrap()
    };
    for shape in [
        "shape = \"crystal\"",
        "shape = \"crystal\"\nsides = 9",
        "shape = \"diamond\"",
        "shape = \"pyramid\"",
        "shape = \"pyramid\"\nsides = 5",
        "shape = \"pyramid\"\nsides = 3",
    ] {
        let mesh = recipe(shape);
        let tris = mesh.rest_triangles();
        assert!(!tris.is_empty());
        for t in &tris {
            assert!(
                t.normals[0] == t.normals[1] && t.normals[1] == t.normals[2],
                "{shape}: a triangle with three normals is smooth-shaded"
            );
        }
        let faceted = {
            let src = format!("id = \"facets\"\nscale = 1.0\nkeep_origin = true\n[[parts]]\n{shape}\n");
            toml::from_str::<MeshRecipe>(&src).unwrap().compile().unwrap()
        };
        let verts = |m: &MeshAsset| m.parts.iter().map(|p| p.vertices.len()).sum::<usize>();
        assert_eq!(verts(&mesh), verts(&faceted), "{shape}: `smooth` changes nothing for it");
    }
    // The curved shapes still smooth.
    let sphere = recipe("shape = \"sphere\"");
    assert!(sphere.rest_triangles().iter().any(|t| t.normals[0] != t.normals[1]));
}

/// `smooth_normals` merges corners that are within the tolerance, whichever side of a rounding
/// boundary they fall on: seam vertices that differ by float noise still get one normal.
#[test]
fn smooth_normals_merges_corners_across_a_rounding_boundary() {
    // Extent 2 gives a tolerance of 2e-5. A corner at 4e-6 and one at 1.6e-5 are 1.2e-5 apart,
    // inside it, but a grid of 2e-5 cells that rounds puts them either side of 1e-5.
    let build = |xa: f32, xb: f32| {
        let mut pb = PartBuilder::new(0);
        // A flat triangle and a bent one meeting along the seam (x about 0, y 0..1).
        pb.add_tri([[xa, 0.0, 0.0], [xa, 1.0, 0.0], [-1.0, 0.5, 0.0]], [0.0, 0.0, -1.0], WHITE, 0.5, 0.0);
        pb.add_tri([[xb, 0.0, 0.0], [xb, 1.0, 0.0], [1.0, 0.5, 1.0]], [0.0, 0.0, 1.0], WHITE, 0.5, 0.0);
        pb.smooth_normals(std::f32::consts::PI);
        pb.finish()
    };
    let seam_normals = |part: &MeshPart| {
        let n = |ti: usize| {
            let t = &part.tris[ti];
            // The seam corners are the first two of each triangle.
            [
                part.vertices[t.indices[0] as usize].normal,
                part.vertices[t.indices[1] as usize].normal,
            ]
        };
        (n(0), n(1))
    };
    for (xa, xb) in [(4.0e-6f32, 1.6e-5f32), (1.6e-5, 4.0e-6), (0.0, 0.0), (-1.2e-5, 0.0)] {
        let (a, b) = seam_normals(&build(xa, xb));
        for k in 0..2 {
            for c in 0..3 {
                assert!((a[k][c] - b[k][c]).abs() < 1.0e-4, "({xa}, {xb}) corner {k}: {:?} vs {:?}", a[k], b[k]);
            }
        }
    }
    // Corners farther apart than the tolerance stay separate.
    let (a, b) = seam_normals(&build(0.0, 1.0e-3));
    assert!((0..3).any(|c| (a[0][c] - b[0][c]).abs() > 0.1));
}
