//! Where fix/pose + fix/inst (posing moved to `pose_eval`, per-material ray masks, clipped BVH
//! boxes) meet fix/shading + fix/lights (double-sided and vertex-colour bits, lines): the bits of
//! `GpuMeshTri::material` do not overlap, a material's ray masks reach line triangles too, posing
//! scales a line's radius with its node, and BVH clipping never reads vertex colours as a micro-map.

use manifold_assets::bvh::{RayKind, cpu_ray_mesh_in_cell_kind};
use manifold_assets::bvh_clip::clipped_tri_box;
use manifold_assets::math::pack_tri_material;
use manifold_assets::starter::MeshPlacement;
use manifold_assets::{
    AnimChannel, AnimationClip, AssetRegistry, ChannelValues, CoordSpace, GpuMeshTri, LineBuilder, MESH_MATERIAL_COUNT,
    MeshAsset, MeshMaterial, MeshNode, NO_MESH_TEX, PartBuilder, TRI_FLAG_DOUBLE_SIDED, TRI_FLAG_HASHED_ALPHA,
    TRI_FLAG_LINE, TRI_FLAG_NO_SECONDARY, TRI_FLAG_NO_SHADOW, TRI_FLAG_TRANSMISSIVE, TRI_FLAG_VERTEX_COLOR,
    TRI_MATERIAL_MASK, TRI_MATERIAL_SHIFT, line_segment,
};
use manifold_core::WorldBuilder;
use manifold_core::consts::{CEIL, mat};
use manifold_core::world::{LevelMeta, Pose};

const R: f32 = 0.01;

fn root() -> Vec<MeshNode> {
    vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])]
}

#[test]
fn the_triangle_material_bits_do_not_overlap() {
    let fields = [
        ("metallic and cut-out bytes", 0xFFFF),
        ("material id", TRI_MATERIAL_MASK << TRI_MATERIAL_SHIFT),
        ("no shadow", TRI_FLAG_NO_SHADOW),
        ("no secondary", TRI_FLAG_NO_SECONDARY),
        ("transmissive", TRI_FLAG_TRANSMISSIVE),
        ("hashed alpha / line", TRI_FLAG_HASHED_ALPHA),
        ("double-sided", TRI_FLAG_DOUBLE_SIDED),
        ("vertex colours", TRI_FLAG_VERTEX_COLOR),
    ];
    let mut seen = 0u32;
    for (name, bits) in fields {
        assert_eq!(seen & bits, 0, "{name} overlaps an earlier field");
        seen |= bits;
    }
    assert_eq!(seen, u32::MAX, "every bit has one owner");
    assert_eq!(TRI_FLAG_LINE, TRI_FLAG_HASHED_ALPHA);
    assert!((MESH_MATERIAL_COUNT - 1) as u32 <= TRI_MATERIAL_MASK, "every material table entry fits the id field");
}

#[test]
fn a_masked_double_sided_material_keeps_its_id_and_every_flag() {
    let mut pb = PartBuilder::new(0);
    pb.add_box([-0.25, -0.25, 0.0], [0.25, 0.25, 1.0], [0.6, 0.4, 0.3, 1.0], 0.7, 0.0);
    let mut part = pb.finish();
    part.surface.material = 1;
    let mesh = MeshAsset::finish_full(
        "cloth",
        "test",
        "cloth",
        CoordSpace::ManifoldZUp,
        root(),
        vec![part],
        vec![],
        vec![],
        1.0,
    )
    .with_materials(vec![MeshMaterial {
        name: "cloth".into(),
        double_sided: true,
        casts_shadow: false,
        visible_to_secondary: false,
        ..MeshMaterial::default()
    }]);
    let mut reg = AssetRegistry::empty();
    reg.add_mesh(mesh, false).unwrap();
    let m = reg.mesh("cloth").unwrap();
    let id = u32::from(m.material_ids[0]);
    assert_ne!(id, 0, "a double-sided material has a table entry");
    for tris in [m.posed_triangles(0, 0.0), m.rest_bvh.tris.clone()] {
        for t in &tris {
            assert_eq!((t.material >> TRI_MATERIAL_SHIFT) & TRI_MATERIAL_MASK, id);
            for flag in [TRI_FLAG_DOUBLE_SIDED, TRI_FLAG_NO_SHADOW, TRI_FLAG_NO_SECONDARY] {
                assert_ne!(t.material & flag, 0, "flag {flag:#x} missing from {:#x}", t.material);
            }
            assert_eq!(t.material & (TRI_FLAG_TRANSMISSIVE | TRI_FLAG_LINE | TRI_FLAG_VERTEX_COLOR), 0);
        }
    }
}

#[test]
fn a_node_animated_line_scales_its_radius_with_the_node() {
    let nodes = vec![
        MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3]),
        MeshNode::from_trs("wire", Some(0), [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3]),
    ];
    let mut lb = LineBuilder::new(1);
    lb.add_line(&[[0.0, 0.0, 0.5], [0.5, 0.0, 0.5]], R, [0.8, 0.8, 0.8, 1.0], 0.5, 0.0);
    let clip = AnimationClip::named(
        "grow",
        1.0,
        vec![AnimChannel::linear(
            1,
            vec![0.0, 1.0],
            ChannelValues::Scale(vec![[1.0; 3], [2.0; 3]]),
        )],
    );
    let mesh = MeshAsset::finish("wire", CoordSpace::ManifoldZUp, nodes, vec![lb.finish()], Some(clip), 1.0);
    let radius = |time: f32| {
        let tris = mesh.posed_triangles(0, time);
        assert!(!tris.is_empty());
        let radii: Vec<f32> = tris.iter().map(|t| line_segment(t).expect("a line triangle").radius).collect();
        assert!(radii.iter().all(|r| (r - radii[0]).abs() <= 1.0e-6 * radii[0]), "{radii:?}");
        radii[0]
    };
    let (rest, half) = (radius(0.0), radius(0.5));
    // Normalisation scales the line too, by the same factor at every time.
    assert!((rest - R * mesh.norm_scale).abs() < 1.0e-6, "rest radius {rest}, norm scale {}", mesh.norm_scale);
    assert!((half / rest - 1.5).abs() < 1.0e-4, "the node's 1.5x scale: {half} / {rest}");
}

#[test]
fn a_line_whose_material_casts_no_shadow_lets_shadow_rays_through() {
    let mut b = WorldBuilder::new();
    let room = b.euclidean_room(1, 1, 0.0, CEIL, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, false, 0);
    let world = b.finish(LevelMeta::default());
    let cell = room.at(0, 0);
    for casts_shadow in [true, false] {
        let mut lb = LineBuilder::new(0);
        lb.add_line(&[[0.1, 0.5, 0.6], [0.9, 0.5, 0.6]], R, [0.8, 0.8, 0.8, 1.0], 0.5, 0.0);
        let mut part = lb.finish();
        part.surface.material = 1;
        let mesh = MeshAsset::finish_full(
            "wire",
            "test",
            "wire",
            CoordSpace::ManifoldZUp,
            root(),
            vec![part],
            vec![],
            vec![],
            1.0,
        )
        .with_materials(vec![MeshMaterial { name: "wire".into(), casts_shadow, ..MeshMaterial::default() }]);
        let mut reg = AssetRegistry::empty();
        reg.add_mesh(mesh, false).unwrap();
        let wire = reg.mesh("wire").unwrap();
        let (lo, hi) = (wire.rest_bvh.aabb_min, wire.rest_bvh.aabb_max);
        let centre = [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2])];
        let placements =
            [MeshPlacement { mesh_id: "wire", pose: Pose::new(cell, 0.5, 0.5, 0.0), ..Default::default() }];
        let frame = reg.build_gpu_frame(&world, &placements);
        let empty: &[&[u8]] = &[];
        // Straight down through the line's axis (the mesh is centred on the placement).
        let o = [0.5 + centre[0], 0.5 + centre[1], 1.3];
        let hit = |kind| cpu_ray_mesh_in_cell_kind(&frame, empty, empty, cell, o, [0.0, 0.0, -1.0], 2.0, kind);
        assert!(hit(RayKind::Primary).is_some(), "the camera sees the line (casts_shadow {casts_shadow})");
        assert!(hit(RayKind::Secondary).is_some(), "reflections see the line (casts_shadow {casts_shadow})");
        assert_eq!(hit(RayKind::Shadow).is_some(), casts_shadow, "shadow rays follow the material");
    }
}

#[test]
fn clipping_never_reads_vertex_colours_as_a_micro_map() {
    // An untextured cut-out triangle may carry vertex colours in the micro-map's word; colour bits
    // that look like "transparent" entries must not shrink its box.
    let mut tri = GpuMeshTri {
        v0: [0.0; 3],
        tex_layer: NO_MESH_TEX,
        e1: [1.0, 0.0, 0.0],
        rgba: 0xFFFF_FFFF,
        e2: [0.0, 1.0, 0.0],
        rough_emit: 0,
        normals: [0; 3],
        material: pack_tri_material(0.0, 0.5),
        uv01: [0.0; 4],
        uv2: [0.0; 4],
    };
    // These colours pack the micro-map word to 0xAAAA_AAAA: every sub-triangle reads "transparent".
    let (a, b) = (42.0 / 127.0, 85.0 / 127.0);
    tri.set_vertex_colors([[a, b, a], [b, a, b], [0.5, 0.5, 0.5]]);
    assert!(tri.has_vertex_colors());
    assert_eq!(tri.uv2[2].to_bits(), 0xAAAA_AAAA);
    assert_eq!(clipped_tri_box(&tri), tri.aabb(), "a vertex-coloured triangle keeps its full box");
}
