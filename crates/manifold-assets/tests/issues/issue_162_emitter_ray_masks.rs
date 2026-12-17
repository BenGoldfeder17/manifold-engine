//! Issue 162 follow-up: a placement the camera does not see (`RayMask::NO_PRIMARY`) is not a
//! sampled area light, whether the frame builder extracts the lights or a hand-built frame calls
//! `extract_emissive_lights_for_frame` (both used to disagree on it).

use manifold_assets::bvh::RayMask;
use manifold_assets::starter::MeshPlacement;
use manifold_assets::{
    AssetRegistry, CoordSpace, INST_FLAG_SAMPLED_EMITTER, MeshAsset, MeshGpuFrame, MeshImportOptions, MeshMaterial,
    MeshNode, MeshOrigin, NO_MESH_TEX, PartBuilder, extract_emissive_lights_for_frame,
};
use manifold_core::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::world::{LevelMeta, Pose};

/// A bright emissive panel facing down.
fn panel_registry() -> AssetRegistry {
    let mut reg = AssetRegistry::empty();
    let em_mat = MeshMaterial {
        name: "emissive_panel".to_string(),
        roughness: 0.5,
        emissive: [40.0; 3],
        sampled_emitter: true,
        ..MeshMaterial::default()
    };
    let mut pb = PartBuilder::new(0);
    pb.set_texture(NO_MESH_TEX);
    pb.add_quad(
        [[-0.25, -0.25, 0.0], [-0.25, 0.25, 0.0], [0.25, 0.25, 0.0], [0.25, -0.25, 0.0]],
        [0.0, 0.0, -1.0],
        [1.0, 1.0, 1.0, 1.0],
        0.5,
        0.0,
    );
    let mut part = pb.finish();
    part.surface.material = 1;
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    let asset = MeshAsset::finish_full_with_options(
        "panel",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![part],
        Vec::new(),
        Vec::new(),
        MeshImportOptions { origin: MeshOrigin::Authored, ..MeshImportOptions::scale(1.0) },
    )
    .with_materials(vec![em_mat]);
    reg.add_mesh(asset, false).expect("add panel");
    reg
}

fn lights(frame: &MeshGpuFrame) -> (usize, bool) {
    (frame.emissive_lights.len(), frame.instances.iter().any(|i| i.meta[2] & INST_FLAG_SAMPLED_EMITTER != 0))
}

#[test]
fn builder_and_hand_built_extraction_agree_on_ray_masks() {
    let mut b = WorldBuilder::new();
    let patch = b.euclidean_room(3, 3, 0.0, 2.0, mat::CONCRETE, mat::CONCRETE, mat::CONCRETE, false, 0);
    let world = b.finish(LevelMeta::default());
    let reg = panel_registry();
    for (mask, lit) in [
        (RayMask::ALL, true),
        (RayMask::NO_SHADOW, true),
        (RayMask::NO_PRIMARY, false),
        (RayMask::SECONDARY_ONLY, false),
        (RayMask::NO_SECONDARY, false),
        (RayMask::SHADOW_ONLY, false),
        (RayMask::PRIMARY_ONLY, false),
    ] {
        let placements = [MeshPlacement {
            mesh_id: "panel",
            pose: Pose::new(patch.at(1, 1), 0.5, 0.5, 0.0),
            z_offset: 1.85,
            ray_mask: mask,
            ..MeshPlacement::default()
        }];
        let built = reg.build_gpu_frame(&world, &placements);
        assert!(!built.instances.is_empty(), "{mask:?}: placed");
        let (n, flagged) = lights(&built);
        assert_eq!((n > 0, flagged), (lit, lit), "{mask:?}: the frame builder");
        let mut hand = built.clone();
        hand.emissive_lights.clear();
        for inst in &mut hand.instances {
            inst.meta[2] &= !INST_FLAG_SAMPLED_EMITTER;
        }
        extract_emissive_lights_for_frame(&mut hand, &reg.mesh_materials);
        let (n_hand, flagged_hand) = lights(&hand);
        assert_eq!((n_hand > 0, flagged_hand), (lit, lit), "{mask:?}: extract_emissive_lights_for_frame");
    }
}
