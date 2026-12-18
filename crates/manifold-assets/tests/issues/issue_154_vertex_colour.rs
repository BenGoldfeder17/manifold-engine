//! Issue #154: per-vertex colour reaches `GpuMeshTri` (3 x RGB777 in the micro-map and tangent
//! words of triangles that need neither).

use manifold_assets::gltf_import::{load_gltf_bytes, load_gltf_bytes_with_report};
use manifold_assets::gltf_mesh::{AnimChannel, AnimationClip, ChannelValues, MESH_TEX_BYTES, MeshImportOptions};
use manifold_assets::opacity_micromap::{clear_micromaps, fill_micromaps};
use manifold_assets::tangents::generate_part_tangents;
use manifold_assets::{
    CoordSpace, GpuMeshTri, MeshAsset, MeshNode, PartBuilder, TANGENT_PRESENT_BIT, TRI_FLAG_VERTEX_COLOR,
    VERTEX_COLOR_MAX, pack_vertex_colors, unpack_vertex_colors, vertex_color_eligible,
};

const RED: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
const GREEN: [f32; 4] = [0.0, 1.0, 0.0, 1.0];
const BLUE: [f32; 4] = [0.0, 0.0, 1.0, 1.0];
const GREY: [f32; 4] = [0.5, 0.5, 0.5, 1.0];
const QUAD: [[f32; 3]; 4] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 1.0], [0.0, 0.0, 1.0]];
const UVS: [[f32; 2]; 4] = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];

fn root() -> Vec<MeshNode> {
    vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])]
}

fn gradient_part() -> PartBuilder {
    let mut pb = PartBuilder::new(0);
    pb.add_quad_colors(QUAD, UVS, [0.0, -1.0, 0.0], [RED, GREEN, BLUE, GREY], 0.8, 0.0);
    pb
}

fn gradient_mesh() -> MeshAsset {
    MeshAsset::finish("gradient", CoordSpace::ManifoldZUp, root(), vec![gradient_part().finish()], None, 1.0)
}

fn close(a: [f32; 3], b: [f32; 3], tol: f32) -> bool {
    (0..3).all(|k| (a[k] - b[k]).abs() <= tol)
}

#[test]
fn packing_round_trips_within_half_a_step_and_never_sets_the_tangent_bit() {
    let half_step = 0.5 / VERTEX_COLOR_MAX as f32 + 1.0e-6;
    let mut seed = 0x1234_5678u32;
    let mut next = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 8) as f32 / (1u32 << 24) as f32
    };
    for _ in 0..2000 {
        let cols = [[next(), next(), next()], [next(), next(), next()], [next(), next(), next()]];
        let (w0, w1) = pack_vertex_colors(cols);
        assert_eq!(w1 & TANGENT_PRESENT_BIT, 0, "the tangent-present bit must stay clear");
        let back = unpack_vertex_colors(w0, w1);
        for v in 0..3 {
            assert!(close(back[v], cols[v], half_step), "{cols:?} -> {back:?}");
        }
    }
    // Extremes use every bit of both words and still come back exactly.
    let (w0, w1) = pack_vertex_colors([[1.0; 3]; 3]);
    assert_eq!((w0, w1), (u32::MAX, 0x7FFF_FFFF));
    assert_eq!(unpack_vertex_colors(w0, w1), [[1.0; 3]; 3]);
    assert_eq!(pack_vertex_colors([[0.0; 3]; 3]), (0, 0));
    assert_eq!(pack_vertex_colors([[f32::NAN, -3.0, 9.0]; 3]), pack_vertex_colors([[0.0, 0.0, 1.0]; 3]));
}

#[test]
fn a_shared_vertex_has_the_same_colour_in_both_triangles() {
    let mesh = gradient_mesh();
    assert!(mesh.parts[0].surface.vertex_colors);
    let tris = &mesh.rest_bvh.tris;
    assert_eq!(tris.len(), 2);
    let find = |want: [f32; 4]| -> Vec<[f32; 3]> {
        tris.iter()
            .flat_map(|t| t.vertex_colors().expect("flagged"))
            .filter(|c| close(*c, [want[0], want[1], want[2]], 0.005))
            .collect()
    };
    // Corners 0 (red) and 2 (blue) are used by both triangles of the quad.
    for corner in [RED, BLUE] {
        let got = find(corner);
        assert_eq!(got.len(), 2);
        assert_eq!(got[0], got[1], "no seam along the diagonal");
    }
    assert_eq!(find(GREEN).len(), 1);
    assert_eq!(find(GREY).len(), 1);
}

#[test]
fn colour_at_interpolates_and_the_flat_colour_stays_the_mean() {
    let mesh = gradient_mesh();
    for tri in &mesh.rest_bvh.tris {
        assert!(tri.has_vertex_colors());
        let [c0, c1, c2] = tri.vertex_colors().unwrap();
        assert!(close(tri.color_at(0.0, 0.0), c0, 1.0e-6));
        assert!(close(tri.color_at(1.0, 0.0), c1, 1.0e-6));
        assert!(close(tri.color_at(0.0, 1.0), c2, 1.0e-6));
        let mid = tri.color_at(1.0 / 3.0, 1.0 / 3.0);
        let mean = [0, 1, 2].map(|k| (c0[k] + c1[k] + c2[k]) / 3.0);
        assert!(close(mid, mean, 1.0e-5));
        // `rgba` is the mean of the three corners (8 bits against 7: within one step of each).
        let flat = manifold_assets::math::unpack_rgba8(tri.rgba);
        assert!(close([flat[0], flat[1], flat[2]], mean, 0.01), "{flat:?} vs {mean:?}");
        assert_eq!(flat[3], 1.0);
    }
    // A triangle without the flag answers with its flat colour everywhere.
    let mut pb = PartBuilder::new(0);
    pb.add_quad(QUAD, [0.0, -1.0, 0.0], [0.2, 0.4, 0.6, 1.0], 0.8, 0.0);
    let flat = MeshAsset::finish("flat", CoordSpace::ManifoldZUp, root(), vec![pb.finish()], None, 1.0);
    let t = &flat.rest_bvh.tris[0];
    assert!(!t.has_vertex_colors() && t.vertex_colors().is_none());
    assert_eq!(t.material & TRI_FLAG_VERTEX_COLOR, 0);
    assert_eq!((t.uv2[2].to_bits(), t.uv2[3].to_bits()), (0, 0), "flat parts pack exactly as before");
    assert!(close(t.color_at(0.3, 0.3), [0.2, 0.4, 0.6], 0.003));
}

#[test]
fn triangles_that_need_the_words_keep_their_flat_colour() {
    assert!(vertex_color_eligible(0, manifold_assets::NO_MESH_TEX, false));
    assert!(vertex_color_eligible(0, 3, false), "textured and opaque: eligible");
    assert!(vertex_color_eligible(0x80 << 8, manifold_assets::NO_MESH_TEX, false), "untextured cut-out: eligible");
    assert!(!vertex_color_eligible(0x80 << 8, 3, false), "a textured cut-out needs the micro-map word");
    assert!(!vertex_color_eligible(0, manifold_assets::NO_MESH_TEX, true), "tangents need the tangent word");

    // A part with vertex tangents: colours fall back to the flat colour, tangents are kept.
    let mut part = gradient_part().finish();
    part.surface.tangents = generate_part_tangents(&part);
    assert_eq!(part.surface.tangents.len(), part.vertices.len());
    let mesh = MeshAsset::finish("tan", CoordSpace::ManifoldZUp, root(), vec![part], None, 1.0);
    for t in &mesh.rest_bvh.tris {
        assert!(!t.has_vertex_colors());
        assert_ne!(t.uv2[3].to_bits() & TANGENT_PRESENT_BIT, 0);
    }

    // A textured cut-out part: the micro-map keeps its word.
    let mut pb = PartBuilder::new(0);
    pb.set_texture(0);
    pb.set_alpha_cutoff(0.5);
    pb.add_quad_colors(QUAD, UVS, [0.0, -1.0, 0.0], [RED, GREEN, BLUE, GREY], 0.8, 0.0);
    let mut mesh = MeshAsset::finish("cut", CoordSpace::ManifoldZUp, root(), vec![pb.finish()], None, 1.0);
    mesh.push_texture(vec![255u8; MESH_TEX_BYTES]).unwrap();
    assert!(mesh.posed_triangles(0, 0.0).iter().all(|t| !t.has_vertex_colors()));
}

#[test]
fn the_micromap_passes_leave_vertex_colours_alone() {
    let mut mesh = gradient_mesh();
    // Give the mesh a texture so `fill_micromaps` does not take its early exit.
    mesh.push_texture(vec![255u8; MESH_TEX_BYTES]).unwrap();
    let before: Vec<GpuMeshTri> = mesh.posed_triangles(0, 0.0);
    assert!(before.iter().all(GpuMeshTri::has_vertex_colors));
    let mut filled = before.clone();
    fill_micromaps(&mut filled, &mesh);
    assert_eq!(filled, before);
    let mut cleared = before.clone();
    clear_micromaps(&mut cleared);
    assert_eq!(cleared, before);
    // A mesh without textures takes the early exit, which clears: colours must survive that too.
    let bare = gradient_mesh();
    let mut tris = bare.posed_triangles(0, 0.0);
    let want = tris.clone();
    fill_micromaps(&mut tris, &bare);
    assert_eq!(tris, want);
    assert_eq!(bare.rest_bvh.tris.len(), 2);
    assert!(bare.rest_bvh.tris.iter().all(GpuMeshTri::has_vertex_colors), "the cached rest pose keeps them");
}

#[test]
fn an_animated_pose_keeps_the_colours() {
    let nodes = vec![
        MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3]),
        MeshNode::from_trs("arm", Some(0), [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3]),
    ];
    let mut pb = PartBuilder::new(1);
    pb.add_quad_colors(QUAD, UVS, [0.0, -1.0, 0.0], [RED, GREEN, BLUE, GREY], 0.8, 0.0);
    let clip = AnimationClip::named(
        "lift",
        1.0,
        vec![AnimChannel::linear(
            1,
            vec![0.0, 1.0],
            ChannelValues::Translation(vec![[0.0, 0.0, 0.0], [0.0, 0.0, 0.5]]),
        )],
    );
    let mesh = MeshAsset::finish("anim", CoordSpace::ManifoldZUp, nodes, vec![pb.finish()], Some(clip), 1.0);
    let rest = mesh.posed_triangles(0, 0.0);
    let moved = mesh.posed_triangles(0, 0.5);
    assert_ne!(rest[0].v0, moved[0].v0, "the pose moved");
    for (a, b) in rest.iter().zip(&moved) {
        assert!(a.has_vertex_colors() && b.has_vertex_colors());
        assert_eq!(a.vertex_colors(), b.vertex_colors());
    }
}

#[test]
fn export_writes_the_gradient_and_an_import_shows_it_again() {
    let mesh = gradient_mesh();
    let glb = mesh.export_glb_bytes();
    let (back, report) = load_gltf_bytes_with_report("gradient", &glb, &MeshImportOptions::target_height(1.0)).unwrap();
    // The file carries per-vertex COLOR_0; with full UVs the importer bakes it into a texture layer.
    assert!(report.kept.iter().any(|l| l.contains("vertex colours baked")), "{report:?}");
    assert_eq!(back.textures.len(), 1);
    let layer = &back.textures[0];
    let texel = |u: f32, v: f32| {
        let (x, y) = ((u * 255.0) as usize, (v * 255.0) as usize);
        let i = (y * 256 + x) * 4;
        [layer[i], layer[i + 1], layer[i + 2]]
    };
    let near_red = texel(0.02, 0.02);
    let near_blue = texel(0.98, 0.98);
    assert!(near_red[0] > 200 && near_red[2] < 60, "{near_red:?}");
    assert!(near_blue[2] > 200 && near_blue[0] < 60, "{near_blue:?}");
}

/// A glTF triangle strip quad with `COLOR_0` and no `TEXCOORD_0`: it cannot be baked.
fn glb_without_uvs() -> Vec<u8> {
    // Linear glTF colours: red, green, blue, mid grey.
    glb_without_uvs_coloured([RED, GREEN, BLUE, [0.2140, 0.2140, 0.2140, 1.0]])
}

fn glb_without_uvs_coloured(colours: [[f32; 4]; 4]) -> Vec<u8> {
    let positions: [[f32; 3]; 4] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]];
    let indices: [u32; 6] = [0, 1, 2, 0, 2, 3];
    let mut bin: Vec<u8> = Vec::new();
    for p in positions {
        p.iter().for_each(|c| bin.extend_from_slice(&c.to_le_bytes()));
    }
    for c in colours {
        c.iter().for_each(|x| bin.extend_from_slice(&x.to_le_bytes()));
    }
    for i in indices {
        bin.extend_from_slice(&i.to_le_bytes());
    }
    let doc = serde_json::json!({
        "asset": { "version": "2.0" },
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "mesh": 0 }],
        "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0, "COLOR_0": 1 }, "indices": 2 }] }],
        "buffers": [{ "byteLength": bin.len() }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": 0, "byteLength": 48 },
            { "buffer": 0, "byteOffset": 48, "byteLength": 64 },
            { "buffer": 0, "byteOffset": 112, "byteLength": 24 }
        ],
        "accessors": [
            { "bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3",
              "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0] },
            { "bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC4" },
            { "bufferView": 2, "componentType": 5125, "count": 6, "type": "SCALAR" }
        ]
    });
    let mut json = serde_json::to_vec(&doc).unwrap();
    while !json.len().is_multiple_of(4) {
        json.push(b' ');
    }
    let total = 12 + 8 + json.len() + 8 + bin.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(json.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
    out.extend_from_slice(&json);
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x004E_4942u32.to_le_bytes());
    out.extend_from_slice(&bin);
    out
}

#[test]
fn an_import_that_cannot_bake_draws_the_colours_per_vertex_instead_of_averaging() {
    let glb = glb_without_uvs();
    let (mesh, report) = load_gltf_bytes_with_report("no_uv", &glb, &MeshImportOptions::target_height(1.0)).unwrap();
    assert!(mesh.textures.is_empty(), "nothing is baked without UVs");
    assert!(
        report
            .kept
            .iter()
            .any(|l| l.contains("vertex colours drawn per vertex") && l.contains("no texture coordinates")),
        "{report:?}"
    );
    assert!(report.dropped.iter().all(|l| !l.contains("averaged per triangle")), "{report:?}");
    assert!(mesh.parts[0].surface.vertex_colors);
    let tris = &mesh.rest_bvh.tris;
    assert_eq!(tris.len(), 2);
    let corners: Vec<[f32; 3]> = tris.iter().flat_map(|t| t.vertex_colors().expect("per-vertex colours")).collect();
    // glTF linear colours arrive sRGB-encoded: pure channels stay pure, linear 0.214 is sRGB 0.5.
    for want in [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.5, 0.5, 0.5]] {
        assert!(corners.iter().any(|c| close(*c, want, 0.006)), "missing {want:?} in {corners:?}");
    }
    assert_eq!(load_gltf_bytes("no_uv", &glb, 1.0).unwrap().rest_bvh.tris, mesh.rest_bvh.tris, "deterministic");
}

/// Per-vertex drawing carries colour only, so a primitive whose `COLOR_0` varies in alpha alone is
/// reported as averaged, not as drawn per vertex (review of #154).
#[test]
fn colours_that_vary_in_alpha_alone_are_reported_as_averaged() {
    let grey = |a: f32| [0.2140, 0.2140, 0.2140, a];
    let glb = glb_without_uvs_coloured([grey(1.0), grey(0.2), grey(1.0), grey(0.2)]);
    let (mesh, report) =
        load_gltf_bytes_with_report("alpha_only", &glb, &MeshImportOptions::target_height(1.0)).unwrap();
    assert!(report.kept.iter().all(|l| !l.contains("drawn per vertex")), "{report:?}");
    assert!(
        report
            .dropped
            .iter()
            .any(|l| l.contains("vertex alpha averaged per triangle") && l.contains("no texture coordinates")),
        "{report:?}"
    );
    assert!(!mesh.parts[0].surface.vertex_colors, "nothing to draw per vertex");

    // Colour and alpha both varying: the colours are drawn per vertex and the report says the
    // alpha is averaged.
    let glb = glb_without_uvs_coloured([[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 0.3], [0.0, 0.0, 1.0, 1.0], grey(0.3)]);
    let (mesh, report) = load_gltf_bytes_with_report("both", &glb, &MeshImportOptions::target_height(1.0)).unwrap();
    assert!(mesh.parts[0].surface.vertex_colors);
    assert!(
        report
            .kept
            .iter()
            .any(|l| l.contains("vertex colours drawn per vertex") && l.contains("vertex alpha averaged per triangle")),
        "{report:?}"
    );
}

/// The CPU mesh tracer (`manifold shot --cpu`, the CPU twins) shades a vertex-coloured triangle
/// per vertex, as `mesh_tri_color` does on the GPU, not with the triangle's flat mean colour.
#[test]
fn the_cpu_tracer_reads_vertex_colours_like_the_gpu() {
    use manifold_assets::starter::MeshPlacement;
    use manifold_assets::{AssetRegistry, cpu_ray_mesh_in_cell};
    use manifold_core::builder::WorldBuilder;
    use manifold_core::consts::mat;
    use manifold_core::world::{GeometryMode, LevelMeta, Pose, SkySettings};

    let mut wb = WorldBuilder::new();
    wb.euclidean_room(1, 1, 0.0, 2.5, mat::PLASTER, mat::PLASTER, mat::CEIL_TILE, false, 0);
    let world = wb.finish(LevelMeta {
        geometry_mode: GeometryMode::Euclidean,
        sky: SkySettings { enabled: false, ..SkySettings::default() },
        ..LevelMeta::default()
    });
    let mut reg = AssetRegistry::empty();
    reg.add_mesh(gradient_mesh(), false).unwrap();
    let placement = MeshPlacement { mesh_id: "gradient", pose: Pose::new(0, 0.5, 0.5, 0.0), ..Default::default() };
    let frame = reg.build_gpu_frame(&world, &[placement]);

    // The 1 x 1 quad stands in the plane y = 0.5 of the cell, x 0..1, z 0..1: red at the lower
    // left, green lower right, blue upper right, grey upper left.
    let mut seen = Vec::new();
    for (x, z) in [(0.08, 0.08), (0.92, 0.08), (0.92, 0.92), (0.08, 0.92), (0.5, 0.5)] {
        let hit = cpu_ray_mesh_in_cell(&frame, 0, [x, 0.1, z], [0.0, 1.0, 0.0], 2.0).expect("the ray hits the quad");
        let tri = frame.tri(hit.tri_idx).unwrap();
        assert!(tri.has_vertex_colors());
        let want = tri.color_at(hit.bary[0], hit.bary[1]);
        assert!(close(hit.albedo, want, 1.0e-5), "at ({x}, {z}): albedo {:?}, vertex colour {want:?}", hit.albedo);
        seen.push(hit.albedo);
    }
    // Near each corner the colour is that corner's, not the flat mean.
    assert!(seen[0][0] > 0.8 && seen[0][2] < 0.2, "lower left should be red: {:?}", seen[0]);
    assert!(seen[2][2] > 0.8 && seen[2][0] < 0.2, "upper right should be blue: {:?}", seen[2]);
}

#[test]
fn a_mirroring_transform_keeps_each_corner_colour_with_its_corner() {
    // `set_transform` (issue #136) applies to coloured triangles too: a mirror reverses the
    // winding, and each colour must stay on its own corner.
    let pts = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let mut pb = PartBuilder::new(0);
    pb.set_transform(Some([
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [2.0, 0.0, 0.0, 1.0],
    ]));
    pb.add_tri_colors(pts, [[0.0; 2]; 3], [0.0, 0.0, 1.0], [RED, GREEN, BLUE], 0.5, 0.0);
    let part = pb.finish();
    assert!(part.surface.vertex_colors);
    let corner = |i: u32| part.vertices[i as usize];
    let idx = part.tris[0].indices;
    for &i in &idx {
        let v = corner(i);
        let source = [2.0 - v.pos[0], v.pos[1], v.pos[2]];
        let k = pts.iter().position(|p| p == &source).unwrap_or_else(|| panic!("{:?} is not a mirrored corner", v.pos));
        assert_eq!(v.color, [RED, GREEN, BLUE][k], "corner {k}");
    }
    // The reversed winding faces the way the (mirrored) normal points.
    let [a, b, c] = idx.map(|i| corner(i).pos);
    let (e1, e2) = ([b[0] - a[0], b[1] - a[1], b[2] - a[2]], [c[0] - a[0], c[1] - a[1], c[2] - a[2]]);
    let face = [
        e1[1] * e2[2] - e1[2] * e2[1],
        e1[2] * e2[0] - e1[0] * e2[2],
        e1[0] * e2[1] - e1[1] * e2[0],
    ];
    let n = corner(idx[0]).normal;
    assert!(face[0] * n[0] + face[1] * n[1] + face[2] * n[2] > 0.0, "face {face:?} against normal {n:?}");
}

/// One `add_tri_colors` call turns the part to vertex colours; a triangle built from shared
/// vertices (`add_vertex` + `add_indexed_tri`) in the same part is still drawn in its own colour,
/// as the `add_vertex` rustdoc says, whatever colour its vertices hold.
#[test]
fn an_indexed_triangle_keeps_its_colour_in_a_part_with_vertex_colours() {
    let mut pb = PartBuilder::new(0);
    let ids: Vec<u32> = QUAD.iter().zip(UVS).map(|(p, uv)| pb.add_vertex(*p, [0.0, -1.0, 0.0], uv, [1.0; 4])).collect();
    pb.add_indexed_tri([ids[0], ids[1], ids[2]], RED, 0.5, 0.0).unwrap();
    pb.add_indexed_tri([ids[0], ids[2], ids[3]], RED, 0.5, 0.0).unwrap();
    pb.add_quad_colors(
        [[2.0, 0.0, 0.0], [3.0, 0.0, 0.0], [3.0, 0.0, 1.0], [2.0, 0.0, 1.0]],
        UVS,
        [0.0, -1.0, 0.0],
        [RED, GREEN, BLUE, GREY],
        0.5,
        0.0,
    );
    let part = pb.finish();
    assert!(part.surface.vertex_colors);
    for tri in &part.tris[..2] {
        for i in tri.indices {
            assert_eq!(part.vertices[i as usize].color, RED, "the triangle's colour, not the vertex's white");
        }
    }
    // The gradient triangles keep theirs.
    assert_eq!(part.vertices[part.tris[2].indices[1] as usize].color, GREEN);

    let mesh = MeshAsset::finish_full_with_options(
        "mixed",
        "test",
        "",
        CoordSpace::ManifoldZUp,
        root(),
        vec![part],
        Vec::new(),
        Vec::new(),
        MeshImportOptions::scale(1.0).keep_origin(),
    );
    let drawn: Vec<GpuMeshTri> = mesh.rest_triangles().into_iter().filter(|t| t.has_vertex_colors()).collect();
    assert_eq!(drawn.len(), 4);
    let red_tris =
        drawn.iter().filter(|t| t.vertex_colors().unwrap().iter().all(|c| c[0] > 0.99 && c[1] < 0.01)).count();
    assert_eq!(red_tris, 2, "both indexed triangles draw red");

    // Vertices that already hold the triangle's colour stay shared (no copies).
    let mut pb = PartBuilder::new(0);
    let ids: Vec<u32> = QUAD.iter().zip(UVS).map(|(p, uv)| pb.add_vertex(*p, [0.0, -1.0, 0.0], uv, RED)).collect();
    pb.add_indexed_tri([ids[0], ids[1], ids[2]], RED, 0.5, 0.0).unwrap();
    pb.add_tri_colors(
        [QUAD[0], QUAD[1], QUAD[2]],
        [UVS[0], UVS[1], UVS[2]],
        [0.0, -1.0, 0.0],
        [RED, GREEN, BLUE],
        0.5,
        0.0,
    );
    assert_eq!(pb.finish().vertices.len(), 4 + 3);
}
