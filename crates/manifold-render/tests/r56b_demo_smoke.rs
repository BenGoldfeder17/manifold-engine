//! R56b CPU-only CI smoke test (`docs/ARCHITECTURE.md`, "Realism demo checks"):
//! verifies Quick realism-kit generation, zero dropped import entries, automatic mesh splitting
//! (`R16`), construction and validation of the budget, density, L2, leak-room, and P8 worlds,
//! pose `P1`–`P9` geometry and animation stepping, `.hdr` physical sky round-trip, and CPU
//! path-traced reference (`R74`) self-tests on demo rooms.

use manifold_assets::realism_kit::{KitGroup, KitOptions, KitProfile, MemorySink, generate_into};
use manifold_assets::{ImportLimits, MeshImportOptions, SplitLimits, load_gltf_bytes_split_with_limits};
use manifold_core::validate::validate;
use manifold_render::realism_demo::{
    DEMO_KIT_SEED, DemoPoseId, DemoSet, DemoSuite, MOTION_KEY_CART, MOTION_KEY_CREATURE,
};
use manifold_render::reference::{
    EngineUnits, GPU_PRIMARY_RANGE, RefCamera, RefConfig, RefCrop, RefEnvironment, RefPose, luminance,
    ref_scene_from_pose, render_reference,
};

#[test]
fn kit_quick_import_reports_zero_dropped_and_auto_split_works() {
    let suite = DemoSuite::build(DemoSet::All, KitProfile::Quick).expect("build quick demo suite");
    assert_eq!(suite.kit.total_dropped_entries(), 0, "kit import reports must contain zero dropped entries");
    assert!(!suite.kit.import_reports.is_empty());
    assert_eq!(suite.kit.variant_slots.len(), 32, "density set must register 32 material variants");

    // Verify automatic R16 splitting explicitly on `kit_rock_large` using a small `SplitLimits` cap
    // (mirroring what `MAX_MESH_TRIS = 524,288` triggers on the 1.2M-triangle Full rock).
    let mut sink = MemorySink::default();
    let opts =
        KitOptions { seed: DEMO_KIT_SEED, profile: KitProfile::Quick, groups: vec![KitGroup::Rock, KitGroup::Scale] };
    let manifest = generate_into(&opts, &mut sink).expect("generate quick rock");
    let rock_entry = manifest.mesh("kit_rock_large").expect("kit_rock_large entry");
    let glb = sink.files.get(&rock_entry.file).expect("kit_rock_large.glb");
    let imp = MeshImportOptions::real_scale().keep_origin();
    let (chunks, rep) = load_gltf_bytes_split_with_limits(
        "kit_rock_large",
        glb,
        &imp,
        &ImportLimits::default(),
        SplitLimits { max_tris_per_part: 4_096, ..SplitLimits::default() },
    )
    .expect("split quick rock");
    assert!(chunks.len() >= 3, "expected >= 3 split chunks, got {}", chunks.len());
    assert!(rep.dropped.is_empty(), "split import dropped entries: {:?}", rep.dropped);
    assert!(!rep.split.is_empty(), "ImportReport::split must record the automatic split");
}

#[test]
fn demo_worlds_validate_and_poses_step_deterministically() {
    let suite = DemoSuite::build(DemoSet::All, KitProfile::Quick).expect("build suite");

    for (label, dw) in [
        ("budget", &suite.budget),
        ("density", suite.density.as_ref().expect("density world")),
        ("l2", &suite.l2),
        ("leak_room", &suite.leak_room),
        ("p8", &suite.p8),
    ] {
        let rep = validate(&dw.world);
        assert!(rep.errors.is_empty(), "world '{label}' failed validation: {:?}", rep.errors);
    }

    // Verify density static pool stays revision-stable across repeated builds.
    let dens = suite.density.as_ref().expect("density");
    let f0 = dens.build_frame(&suite.kit.registry, &[]);
    let f1 = dens.build_frame(&suite.kit.registry, &[]);
    assert_eq!(
        f0.pool.as_ref().map(|p| p.key().revision),
        f1.pool.as_ref().map(|p| p.key().revision),
        "density static pool revision must stay stable"
    );
    assert!(!f0.pool_tris().is_empty());

    // Verify all 10 poses build non-empty frames and P6/P8 motion keys toggle cleanly.
    for &pid in DemoPoseId::ALL {
        let spec = suite.pose_spec(pid, DemoSet::Budget);
        let dw = suite.world_for(spec.world_kind);
        assert!((spec.camera.cell as usize) < dw.world.len());
        let dyn_on = suite.dynamic_placements_for_pose(pid, DemoSet::Budget, 5, true);
        let dyn_off = suite.dynamic_placements_for_pose(pid, DemoSet::Budget, 5, false);
        assert_eq!(dyn_on.len(), dyn_off.len());
        assert!(dyn_off.iter().all(|p| p.motion_key == 0), "motion_key must be 0 when object_motion=false");
        let frame = dw.build_frame(&suite.kit.registry, &dyn_on);
        assert!(!frame.instances.is_empty(), "pose {} expected mesh instances", pid.name());
    }

    let p6_0 = suite.dynamic_placements_for_pose(DemoPoseId::P6TrackingMotion, DemoSet::Budget, 0, true);
    let p6_1 = suite.dynamic_placements_for_pose(DemoPoseId::P6TrackingMotion, DemoSet::Budget, 20, true);
    assert_eq!(p6_0[0].motion_key, MOTION_KEY_CREATURE);
    assert_eq!(p6_0[1].motion_key, MOTION_KEY_CART);
    assert_ne!(p6_0[0].pose, p6_1[0].pose);
    assert_ne!(p6_0[1].pose, p6_1[1].pose);

    let p8_p = suite.dynamic_placements_for_pose(DemoPoseId::P8TenCreatures, DemoSet::Budget, 10, true);
    assert_eq!(p8_p.len(), 10);

    // Physical sky `.hdr` round-trip.
    let hdr = std::env::temp_dir().join(format!("manifold_r56b_smoke_{}.hdr", std::process::id()));
    let (w_map, r_map) = DemoSuite::sky_hdr_roundtrip(&hdr).expect("hdr roundtrip");
    let _ = std::fs::remove_file(&hdr);
    assert_eq!(w_map.width(), r_map.width());
    assert_eq!(w_map.height(), r_map.height());
    assert!(r_map.texels().iter().all(|t| t[0].is_finite() && t[1].is_finite() && t[2].is_finite()));
}

#[test]
fn reference_self_test_on_leak_room_and_p2_interior() {
    let suite = DemoSuite::build(DemoSet::Budget, KitProfile::Quick).expect("build budget suite");

    // 1. Leak room: CPU reference dark side must stay strictly black while lit side is brightly lit.
    let leak = &suite.leak_room;
    let leak_frame = leak.build_frame(&suite.kit.registry, &[]);
    let units = EngineUnits { light_profiles: leak.light_profiles.clone(), ..EngineUnits::default() };

    let eval_leak = |x: f32| -> f32 {
        let cam = manifold_core::view::Camera {
            cell: 0,
            pos: [x, 0.50, 0.72],
            yaw: std::f32::consts::FRAC_PI_2,
            pitch: -1.35,
            fov_y: 36.0_f32.to_radians(),
            ..Default::default()
        };
        let pose = RefPose {
            world: &leak.world,
            cells: &leak.cells,
            meshes: Some(&leak_frame),
            registry: &suite.kit.registry,
            camera: cam,
            sky: leak.world.meta.sky,
            dynamic_lights: &leak.dynamic_lights,
            light_color: leak.light_color,
            time_secs: 0.0,
        };
        let tr = ref_scene_from_pose(&pose, RefEnvironment::Black, &units).expect("translate leak");
        let img = render_reference(
            &tr.scene,
            &RefCamera::new(cam, 16, 16),
            RefCrop::full(16, 16),
            &RefConfig {
                spp: 16,
                max_bounces: 4,
                primary_range: GPU_PRIMARY_RANGE,
                threads: 2,
                ..RefConfig::default()
            },
        )
        .expect("render leak");
        assert!(img.radiance.iter().all(|p| p.iter().all(|v| v.is_finite())));
        (img.radiance.iter().map(|&c| f64::from(luminance(c))).sum::<f64>() / img.radiance.len() as f64) as f32
    };
    let lit = eval_leak(0.22);
    let dark = eval_leak(0.78);
    assert!(lit > 5.0, "expected lit leak-room floor > 5 cd/m², got {lit:.3}");
    assert!(dark < 1.0e-5, "expected sealed dark leak-room floor == 0, got {dark:.6}");

    // 2. P2 interior: translates cleanly (0 ignored luminaires) and renders finite lit radiance.
    let spec_p2 = suite.pose_spec(DemoPoseId::P2InteriorWindowPortal, DemoSet::Budget);
    let dw = suite.world_for(spec_p2.world_kind);
    let frame_p2 = dw.build_frame(&suite.kit.registry, &[]);
    let pose_p2 = RefPose {
        world: &dw.world,
        cells: &dw.cells,
        meshes: Some(&frame_p2),
        registry: &suite.kit.registry,
        camera: spec_p2.camera,
        sky: spec_p2.sky,
        dynamic_lights: &spec_p2.dynamic_lights,
        light_color: dw.light_color,
        time_secs: 0.0,
    };
    let units_p2 = EngineUnits { light_profiles: dw.light_profiles.clone(), ..EngineUnits::default() };
    let tr_p2 = ref_scene_from_pose(&pose_p2, RefEnvironment::Constant([500.0; 3]), &units_p2).expect("translate p2");
    assert_eq!(tr_p2.luminaires_ignored, 0);
    let img_p2 = render_reference(
        &tr_p2.scene,
        &RefCamera::new(spec_p2.camera, 16, 16),
        RefCrop::full(16, 16),
        &RefConfig { spp: 8, max_bounces: 4, primary_range: GPU_PRIMARY_RANGE, threads: 2, ..RefConfig::default() },
    )
    .expect("render p2");
    assert!(img_p2.radiance.iter().all(|p| p.iter().all(|v| v.is_finite())));
    let mean_p2 =
        (img_p2.radiance.iter().map(|&c| f64::from(luminance(c))).sum::<f64>() / img_p2.radiance.len() as f64) as f32;
    assert!(mean_p2 > 1.0, "expected lit P2 interior radiance > 1 cd/m², got {mean_p2:.3}");
}
