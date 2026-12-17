//! Issue 138 follow-up on node rest transforms: a node with a negative scale (a mirrored limb)
//! keeps its surfaces facing out (the posing path reverses the winding and the normals of parts
//! on a mirroring node, for recipes, meshes built in code and imported files alike), and a node
//! number that is not finite is an error instead of a mesh of NaN triangles.

use manifold_assets::math::{QUAT_IDENTITY, oct_decode_snorm16};
use manifold_assets::{
    AnimChannel, AnimationClip, ChannelValues, CoordSpace, GpuMeshTri, Interpolation, MeshAsset, MeshImportOptions,
    MeshNode, MeshRecipe, PartBuilder, load_gltf_bytes_with_options,
};

fn compile(body: &str) -> MeshAsset {
    let src = format!("id = \"mirror\"\nscale = 1.0\nkeep_origin = true\n{body}\n");
    let r: MeshRecipe = toml::from_str(&src).unwrap_or_else(|e| panic!("recipe does not parse: {e}\n{src}"));
    r.compile().unwrap_or_else(|e| panic!("recipe does not compile: {e}\n{src}"))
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
fn unit(a: [f32; 3]) -> [f32; 3] {
    let l = dot(a, a).sqrt();
    [a[0] / l, a[1] / l, a[2] / l]
}

fn centroid(t: &GpuMeshTri) -> [f32; 3] {
    [0, 1, 2].map(|a| t.v0[a] + (t.e1[a] + t.e2[a]) / 3.0)
}

fn centre(tris: &[GpuMeshTri]) -> [f32; 3] {
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for t in tris {
        for p in [t.v0, [0, 1, 2].map(|a| t.v0[a] + t.e1[a]), [0, 1, 2].map(|a| t.v0[a] + t.e2[a])] {
            for a in 0..3 {
                lo[a] = lo[a].min(p[a]);
                hi[a] = hi[a].max(p[a]);
            }
        }
    }
    [0, 1, 2].map(|a| 0.5 * (lo[a] + hi[a]))
}

/// Every triangle of a convex shape is wound outward and its stored normals point outward.
/// `min_cos` is the least cosine allowed between a stored normal and the face normal.
fn assert_outward(tris: &[GpuMeshTri], min_cos: f32, what: &str) {
    assert!(!tris.is_empty(), "{what}: no triangles");
    // The mean of the triangle centroids is inside a convex shape (the centre of its bounds
    // need not be, for a tilted cone).
    let mut c = [0.0f32; 3];
    for t in tris {
        let p = centroid(t);
        c = [0, 1, 2].map(|a| c[a] + p[a] / tris.len() as f32);
    }
    for (i, t) in tris.iter().enumerate() {
        let out = sub(centroid(t), c);
        let face = unit(cross(t.e1, t.e2));
        assert!(dot(face, out) > 0.0, "{what}: triangle {i} is wound inward");
        for n in t.normals {
            let n = oct_decode_snorm16(n);
            assert!(dot(n, face) >= min_cos, "{what}: triangle {i} normal {n:?} against face normal {face:?}");
        }
    }
}

const SPHERE: &str = "[[parts]]\nshape = \"sphere\"\nnode = \"arm\"\npos = [0.5, 0.0, 0.0]\nradius = 0.2\n";

#[test]
fn a_mirrored_recipe_node_faces_out() {
    for scale in ["[-1.0, 1.0, 1.0]", "[1.0, -1.0, 1.0]", "[1.0, 1.0, -1.0]", "[-1.0, -1.0, -1.0]"] {
        for smooth in [false, true] {
            let m = compile(&format!(
                "[[nodes]]\nname = \"arm\"\nposition = [1.0, 0.0, 0.0]\nscale = {scale}\n{SPHERE}smooth = {smooth}\n"
            ));
            let tris = m.rest_triangles();
            assert_eq!(tris.len(), 120);
            // Smooth parts store the sphere's own normal, flat ones that of their facet.
            assert_outward(&tris, 0.9, &format!("scale {scale} smooth {smooth}"));
        }
    }
    // The mirror moves the part: x = 1 + (-1 * 0.5).
    let m =
        compile(&format!("[[nodes]]\nname = \"arm\"\nposition = [1.0, 0.0, 0.0]\nscale = [-1.0, 1.0, 1.0]\n{SPHERE}"));
    let c = centre(&m.rest_triangles());
    assert!((c[0] - 0.5).abs() < 1e-5 && c[1].abs() < 1e-5 && c[2].abs() < 1e-5, "{c:?}");
}

#[test]
fn every_shape_on_a_stretched_mirror_faces_out() {
    for shape in ["box", "cylinder", "cone", "frustum", "sphere", "crystal", "pyramid", "capsule"] {
        let m = compile(&format!(
            "[[nodes]]\nname = \"arm\"\nposition = [0.3, 0.2, 0.1]\nrotation = [20.0, 30.0, 40.0]\n\
             scale = [-2.0, 1.0, 0.5]\n[[parts]]\nshape = \"{shape}\"\nnode = \"arm\"\npos = [0.4, 0.0, 0.0]\n"
        ));
        // Under a non-uniform scale the stored normals must still follow the stretched faces.
        assert_outward(&m.rest_triangles(), 0.9, shape);
    }
}

#[test]
fn an_unmirrored_node_is_unchanged_and_two_mirrors_cancel() {
    // Two negative components are a half turn, not a mirror: same triangles as the rotation.
    let two = compile(&format!("[[nodes]]\nname = \"arm\"\nscale = [-1.0, -1.0, 1.0]\n{SPHERE}"));
    let turn = compile(&format!("[[nodes]]\nname = \"arm\"\nrotation = [0.0, 0.0, 180.0]\n{SPHERE}"));
    let (a, b) = (two.rest_triangles(), turn.rest_triangles());
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(&b) {
        for k in 0..3 {
            assert!((x.v0[k] - y.v0[k]).abs() < 1e-5 && (x.e1[k] - y.e1[k]).abs() < 1e-5);
            assert!((x.e2[k] - y.e2[k]).abs() < 1e-5);
        }
    }
    assert_outward(&a, 0.9, "two negative scales");

    // A mirrored child of a mirrored parent is not mirrored; a plain child of a mirror is.
    let nested = |child_scale: &str| {
        compile(&format!(
            "[[nodes]]\nname = \"body\"\nscale = [-1.0, 1.0, 1.0]\n\
             [[nodes]]\nname = \"arm\"\nparent = \"body\"\nposition = [0.2, 0.0, 0.0]\nscale = {child_scale}\n{SPHERE}"
        ))
    };
    assert_outward(&nested("[1.0, -1.0, 1.0]").rest_triangles(), 0.9, "mirror of a mirror");
    assert_outward(&nested("[1.0, 1.0, 1.0]").rest_triangles(), 0.9, "child of a mirror");
}

fn code_mesh(scale: [f32; 3], channels: Vec<AnimChannel>) -> MeshAsset {
    let nodes = vec![
        MeshNode::from_trs("root", None, [0.0; 3], QUAT_IDENTITY, [1.0; 3]),
        MeshNode::from_trs("joint", Some(0), [0.0, 0.0, 0.5], QUAT_IDENTITY, scale),
    ];
    let mut pb = PartBuilder::new(1);
    pb.add_box([0.1, -0.05, -0.05], [0.3, 0.05, 0.05], [1.0; 4], 0.5, 0.0);
    let clips = if channels.is_empty() { Vec::new() } else { vec![AnimationClip::named("flip", 1.0, channels)] };
    MeshAsset::finish_full_with_options(
        "mirror_code",
        "test",
        "",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        clips,
        Vec::new(),
        MeshImportOptions::scale(1.0).keep_origin(),
    )
}

#[test]
fn a_mirror_built_in_code_or_keyed_by_a_clip_faces_out() {
    assert_outward(&code_mesh([-1.0, 1.0, 1.0], Vec::new()).rest_triangles(), 0.999, "code-built mirror");

    // A scale channel that mirrors the node for the second half of the clip.
    let ch = AnimChannel {
        interpolation: Interpolation::Step,
        ..AnimChannel::linear(1, vec![0.0, 0.5], ChannelValues::Scale(vec![[1.0, 1.0, 1.0], [-1.0, 1.0, 1.0]]))
    };
    let m = code_mesh([1.0; 3], vec![ch]);
    let before = m.posed_triangles(0, 0.25);
    let after = m.posed_triangles(0, 0.75);
    assert_outward(&before, 0.999, "before the mirror key");
    assert_outward(&after, 0.999, "after the mirror key");
    assert!(centre(&before)[0] > 0.0 && centre(&after)[0] < 0.0);
}

#[test]
fn a_mirrored_node_survives_a_glb_round_trip() {
    let m = compile(&format!("[[nodes]]\nname = \"arm\"\nscale = [-1.0, 1.0, 1.0]\n{SPHERE}smooth = true\n"));
    let back =
        load_gltf_bytes_with_options("mirror", &m.export_glb_bytes(), &MeshImportOptions::scale(1.0).keep_origin())
            .expect("the exported .glb imports");
    let tris = back.rest_triangles();
    assert_eq!(tris.len(), 120);
    assert_outward(&tris, 0.9, "re-imported mirror");
    assert!((centre(&tris)[0] + 0.5).abs() < 1e-4);
}

#[test]
fn node_numbers_must_be_finite() {
    let recipe = |node: &str| {
        let src = format!("id = \"n\"\n[[nodes]]\nname = \"arm\"\n{node}\n[[parts]]\nnode = \"arm\"\n");
        toml::from_str::<MeshRecipe>(&src).unwrap_or_else(|e| panic!("recipe does not parse: {e}\n{src}"))
    };
    for (key, value) in [
        ("position", "[nan, 0.0, 0.0]"),
        ("position", "[0.0, 0.0, inf]"),
        ("anim_duration", "nan"),
        ("anim_duration", "inf"),
        ("anim_amplitude", "nan"),
        ("anim_amplitude", "-inf"),
    ] {
        let e = recipe(&format!("anim = \"bob_z\"\n{key} = {value}")).compile().err();
        let e = e.unwrap_or_else(|| panic!("{key} = {value} compiled"));
        assert!(e.contains("node 'arm'") && e.contains(key) && e.contains("finite"), "{key} = {value}: {e}");
    }
    // Ordinary values still build, and an animated node poses to finite triangles.
    let m = recipe("anim = \"bob_z\"\nposition = [0.2, 0.0, 0.1]\nanim_amplitude = 0.05").compile().expect("builds");
    for t in m.posed_triangles(0, 0.3) {
        assert!(t.v0.iter().chain(&t.e1).chain(&t.e2).all(|v| v.is_finite()));
    }
}
