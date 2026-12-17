//! Issue #158: a line primitive. `LineBuilder` builds proxy prisms whose triangles carry
//! `TRI_FLAG_LINE`; every triangle gives back its segment and radius (also after the mesh is
//! scaled), the CPU tracers hit the segment's capsule at the true radius (not the proxy), a glowing
//! line is no area light, the recipe shape `line` builds one, and the glTF export writes a tube of
//! the true radius.

use manifold_assets::gltf_import::load_gltf_bytes;
use manifold_assets::starter::MeshPlacement;
use manifold_assets::{
    AssetRegistry, CoordSpace, INST_FLAG_SAMPLED_EMITTER, LINE_DEFAULT_MAX_WIDTH, LINE_PROXY_FIT, LineBuilder,
    MeshAsset, MeshImportOptions, MeshNode, MeshOrigin, MeshRecipe, NO_MESH_TEX, TRI_FLAG_DOUBLE_SIDED,
    TRI_FLAG_HASHED_ALPHA, TRI_FLAG_LINE, cpu_ray_mesh_in_cell, line_segment,
};
use manifold_core::WorldBuilder;
use manifold_core::consts::{CEIL, mat};
use manifold_core::world::{LevelMeta, Pose};

const R: f32 = 0.002;
const POINTS: [[f32; 3]; 3] = [[0.1, 0.5, 0.6], [0.5, 0.5, 0.6], [0.9, 0.5, 0.9]];

fn line_mesh(id: &str, scale: f32, emit: f32) -> MeshAsset {
    let mut lb = LineBuilder::new(0);
    assert_eq!(lb.add_line(&POINTS, R, [0.9, 0.2, 0.1, 1.0], 0.6, emit), 16, "8 triangles per segment");
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish_full_with_options(
        id,
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![lb.finish()],
        Vec::new(),
        Vec::new(),
        MeshImportOptions { origin: MeshOrigin::Authored, ..MeshImportOptions::scale(scale) },
    )
}

fn dist(a: [f32; 3], b: [f32; 3]) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

#[test]
fn every_proxy_triangle_gives_back_its_segment_and_radius() {
    assert_eq!(TRI_FLAG_LINE, TRI_FLAG_HASHED_ALPHA, "the line flag is the reserved hashed-coverage bit");
    for scale in [1.0f32, 2.5] {
        let mesh = line_mesh("line", scale, 0.0);
        assert!(mesh.parts[0].surface.line && mesh.parts[0].surface.double_sided);
        let tris = &mesh.rest_bvh.tris;
        assert_eq!(tris.len(), 16);
        let scaled = |p: [f32; 3]| p.map(|c| c * scale);
        for (i, t) in tris.iter().enumerate() {
            assert_ne!(t.material & TRI_FLAG_LINE, 0);
            assert_ne!(t.material & TRI_FLAG_DOUBLE_SIDED, 0, "a line is never 'inside geometry' for probes");
            assert_eq!(t.tex_layer, NO_MESH_TEX);
            let seg = line_segment(t).expect("a line triangle");
            let same = |a: [f32; 3], b: [f32; 3]| {
                let (a, b) = (scaled(a), scaled(b));
                (dist(seg.a, a) < 1.0e-4 && dist(seg.b, b) < 1.0e-4)
                    || (dist(seg.a, b) < 1.0e-4 && dist(seg.b, a) < 1.0e-4)
            };
            assert!(
                same(POINTS[0], POINTS[1]) || same(POINTS[1], POINTS[2]),
                "scale {scale}, triangle {i}: segment {:?}-{:?} is not one of the line's",
                seg.a,
                seg.b
            );
            assert!((seg.radius - R * scale).abs() < 1.0e-6, "radius scales with the mesh: {}", seg.radius);
            let want_max = 0.5 * LINE_DEFAULT_MAX_WIDTH * scale;
            assert!(
                (seg.max_radius - want_max).abs() < 1.0e-5,
                "the proxy holds the default width: {}",
                seg.max_radius
            );
            assert!(seg.max_radius >= seg.radius);
        }
        const { assert!(LINE_PROXY_FIT < std::f32::consts::FRAC_1_SQRT_2, "the capsule fits inside the square prism") };
    }
}

#[test]
fn cpu_rays_hit_the_true_capsule_not_the_proxy() {
    let mut b = WorldBuilder::new();
    let room = b.euclidean_room(1, 1, 0.0, CEIL, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, false, 0);
    let world = b.finish(LevelMeta::default());
    let cell = room.at(0, 0);
    let mut reg = AssetRegistry::empty();
    reg.add_mesh(line_mesh("line", 1.0, 0.0), false).unwrap();
    let placements = [MeshPlacement { mesh_id: "line", pose: Pose::new(cell, 0.0, 0.0, 0.0), ..Default::default() }];
    let frame = reg.build_gpu_frame(&world, &placements);
    // Rays straight down (-z) onto the first segment (along +x at y = 0.5, z = 0.6 in the cell).
    let shoot = |y: f32| cpu_ray_mesh_in_cell(&frame, cell, [0.3, y, 1.6], [0.0, 0.0, -1.0], 10.0);
    let centre = shoot(0.5).expect("a ray through the axis hits the line");
    assert!((centre.t - (1.0 - R)).abs() < 2.0e-5, "it stops on the capsule, R above the axis: t = {}", centre.t);
    assert!(centre.normal[2] > 0.99, "the normal points away from the segment: {:?}", centre.normal);
    let grazing = shoot(0.5 + 0.8 * R).expect("a ray within the true radius hits");
    assert!(grazing.t > centre.t, "a ray off the axis meets the round capsule lower down");
    assert!(shoot(0.5 + 1.5 * R).is_none(), "a ray outside the true radius but inside the proxy passes");
    assert!(shoot(0.5 + 10.0 * R).is_none(), "the proxy prism itself is never hit");
}

#[test]
fn a_glowing_line_is_not_extracted_as_an_area_light() {
    let mut b = WorldBuilder::new();
    let room = b.euclidean_room(1, 1, 0.0, CEIL, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, false, 0);
    let world = b.finish(LevelMeta::default());
    let mut reg = AssetRegistry::empty();
    reg.add_mesh(line_mesh("neon", 1.0, 4.0), false).unwrap();
    let placements =
        [MeshPlacement { mesh_id: "neon", pose: Pose::new(room.at(0, 0), 0.0, 0.0, 0.0), ..Default::default() }];
    assert!(reg.build_gpu_frame(&world, &placements).emissive_lights.is_empty());
}

#[test]
fn a_glowing_lines_placement_opt_out_still_drops_its_glow_from_bounce_light() {
    // A glowing line gives no area light, so by default its instance keeps its glow on bounce,
    // rough-reflection and probe hits (no `INST_FLAG_SAMPLED_EMITTER`). `emits_light: false` on the
    // placement promises the glow lights nothing, so the instance is flagged.
    let mut b = WorldBuilder::new();
    let room = b.euclidean_room(1, 1, 0.0, CEIL, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, false, 0);
    let world = b.finish(LevelMeta::default());
    let mut reg = AssetRegistry::empty();
    reg.add_mesh(line_mesh("neon", 1.0, 4.0), false).unwrap();
    let flagged = |emits_light: bool| {
        let placements = [MeshPlacement {
            mesh_id: "neon",
            pose: Pose::new(room.at(0, 0), 0.0, 0.0, 0.0),
            emits_light,
            ..Default::default()
        }];
        let frame = reg.build_gpu_frame(&world, &placements);
        assert!(frame.emissive_lights.is_empty(), "a line is never an area light");
        assert!(!frame.instances.is_empty());
        frame.instances.iter().all(|i| (i.meta[2] & INST_FLAG_SAMPLED_EMITTER) != 0)
    };
    assert!(!flagged(true), "a lit line keeps its glow in bounce light");
    assert!(flagged(false), "an opted-out line glows only to the camera and in sharp reflections");
}

#[test]
fn the_recipe_shape_builds_a_line_and_the_glb_gets_a_true_tube() {
    let recipe: MeshRecipe = toml::from_str(
        "id = \"fence\"\n\
         [[parts]]\nshape = \"box\"\nsize = [0.1, 0.1, 0.6]\n\
         [[parts]]\nshape = \"line\"\nradius = 0.004\npoints = [[0.0, 0.0, 0.5], [1.0, 0.0, 0.5], [1.0, 1.0, 0.5]]\n",
    )
    .unwrap();
    assert!(recipe.parts[1].points.len() == 3);
    let mesh = recipe.compile().unwrap();
    assert_eq!(mesh.parts.len(), 2, "the line is a mesh part of its own");
    let line = mesh.parts.iter().find(|p| p.surface.line).expect("a line part");
    assert_eq!(line.tris.len(), 16);
    let flagged = mesh.rest_bvh.tris.iter().filter(|t| t.material & TRI_FLAG_LINE != 0).count();
    assert_eq!(flagged, 16);
    let r = mesh.rest_bvh.tris.iter().find_map(line_segment).unwrap().radius;

    // glTF cannot mark a line: the file holds a capped tube of the true radius instead.
    let again = load_gltf_bytes("fence", &mesh.export_glb_bytes(), 1.0).unwrap();
    assert!(again.parts.iter().all(|p| !p.surface.line));
    assert!(again.rest_bvh.tris.iter().all(|t| t.material & TRI_FLAG_LINE == 0));
    // The tube is 2 segments x (12 side + 12 cap) triangles.
    let box_tris = mesh.rest_bvh.tris.len() - 16;
    assert_eq!(again.rest_bvh.tris.len(), box_tris + 48);
    // And as thin as the line: every corner of the tube is within the true radius of a segment.
    let tube = manifold_assets::line::line_part_as_tube(line);
    assert!(!tube.surface.line && tube.tris.len() == 48);
    let pts = [[0.0f32, 0.0, 0.5], [1.0, 0.0, 0.5], [1.0, 1.0, 0.5]];
    let seg_dist = |p: [f32; 3], a: [f32; 3], b: [f32; 3]| {
        let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let ap = [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
        let s = ((ap[0] * ab[0] + ap[1] * ab[1] + ap[2] * ab[2]) / (ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2]))
            .clamp(0.0, 1.0);
        dist(p, [a[0] + ab[0] * s, a[1] + ab[1] * s, a[2] + ab[2] * s])
    };
    for v in &tube.vertices {
        let d = seg_dist(v.pos, pts[0], pts[1]).min(seg_dist(v.pos, pts[1], pts[2]));
        assert!(d <= 0.004 * 1.001, "a tube corner {:?} is {d} from the line (radius 0.004)", v.pos);
    }
    let _ = r;
}

#[test]
fn bad_input_adds_nothing() {
    let mut lb = LineBuilder::new(0);
    assert_eq!(lb.add_line(&[[0.0; 3]], R, [1.0; 4], 0.5, 0.0), 0, "one point");
    assert_eq!(lb.add_line(&[[0.0; 3], [0.0; 3]], R, [1.0; 4], 0.5, 0.0), 0, "repeated point");
    assert_eq!(lb.add_line(&POINTS, 0.0, [1.0; 4], 0.5, 0.0), 0, "zero radius");
    assert_eq!(lb.add_line(&POINTS, f32::NAN, [1.0; 4], 0.5, 0.0), 0, "NaN radius");
    assert_eq!(lb.add_line(&[[0.0; 3], [f32::NAN, 0.0, 0.0], [1.0, 0.0, 0.0]], R, [1.0; 4], 0.5, 0.0), 8);
    // A line thicker than the default width gets a proxy big enough for it.
    lb.add_line(&[[0.0; 3], [1.0, 0.0, 0.0]], 0.1, [1.0; 4], 0.5, 0.0);
    let part = lb.finish();
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    let mesh = MeshAsset::finish_full_with_options(
        "thick",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![part],
        Vec::new(),
        Vec::new(),
        MeshImportOptions { origin: MeshOrigin::Authored, ..MeshImportOptions::scale(1.0) },
    );
    let thick = mesh.rest_bvh.tris.iter().filter_map(line_segment).find(|s| s.radius > 0.05).expect("the thick line");
    assert!((thick.radius - 0.1).abs() < 1.0e-6 && thick.max_radius >= thick.radius);
}
