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

/// A double-sided lining authored facing inward (a furnace or glowing room around the receivers,
/// as in the R30b closed-furnace test) glows into the cavity it encloses: a sphere light at its
/// centre would light that cavity a second time, so it stays unextracted. Its faces lie well off
/// the centroid, so they vote, unlike crossed cards through it; authored facing outward it is
/// still a glowing box (a lantern) and fits one sphere light.
#[test]
fn double_sided_inward_lining_is_left_unextracted_and_outward_box_is_a_sphere() {
    let world = test_world();
    let lining = frame_for(emissive_box("furnace_lining", true, true), &world);
    assert!(lining.emissive_lights.is_empty(), "a double-sided inward-facing lining must not become a sphere light");
    let outward = frame_for(emissive_box("lantern_2s", false, true), &world);
    assert_eq!(outward.emissive_lights.len(), 1);
    assert_eq!(outward.emissive_lights[0].shape, EmissiveLightShape::Sphere);
}
