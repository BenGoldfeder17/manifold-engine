use manifold_core::blueprint::{
    CardinalSide, ConnectionBlueprint, ExitBlueprint, LevelBlueprint, RoomBlueprint,
    RoomPoseBlueprint,
};
use manifold_core::consts::{BODY_H, BODY_R, CEIL, mat};
use manifold_core::{
    Body, EdgeKind, EuclideanEmbedding, GeometryMode, GpuCell, LevelMeta, Pose, Surf, WorldBuilder,
    march, try_move, validate, vertex_ring,
};

#[test]
fn gpu_cell_layout_is_192_bytes() {
    assert_eq!(std::mem::size_of::<GpuCell>(), 192);
}

#[test]
fn wgsl_prelude_parses_cleanly_in_naga() {
    let mut src = manifold_core::wgsl::prelude();
    src.push_str(
        r#"
@compute @workgroup_size(1)
fn main() {
    let h = hash_u32(1u, 2u);
    let _o = kind_opening(KIND_DOOR);
    let _d = cross_dir(0u, 2u, false, vec2<f32>(1.0, 0.0));
    if (h == 0u) {}
}
"#,
    );
    let module = naga::front::wgsl::parse_str(&src).expect("WGSL prelude must parse cleanly");
    assert!(!module.entry_points.is_empty());
}

#[test]
fn euclidean_grid_validates_and_maps_world_meters() {
    let mut b = WorldBuilder::new();
    let room = b.euclidean_room(
        4,
        3,
        0.0,
        CEIL,
        mat::WHITE_TILE,
        mat::PLASTER,
        mat::SKY,
        true,
        0,
    );
    b.set_kind(room.at(3, 2), 0, EdgeKind::Exit);
    let meta = LevelMeta {
        name: "Euclidean Courtyard".into(),
        geometry_mode: GeometryMode::Euclidean,
        spawn: Pose::new(room.at(0, 0), 0.5, 0.5, 0.0),
        exits: vec![(room.at(3, 2), 0)],
        ..LevelMeta::default()
    };
    let world = b.finish(meta);
    let rep = validate(&world);
    assert!(rep.ok(), "validation errors: {:?}", rep.errors);
    assert!(rep.stats.is_strictly_euclidean);
    assert_eq!(rep.stats.sky_cells, 12);

    let emb = EuclideanEmbedding::from_world(&world, room.at(0, 0));
    assert!(emb.is_strictly_euclidean);
    let p_m = emb
        .pose_to_meters(&Pose::new(room.at(2, 1), 0.5, 0.5, 0.0), 0.0)
        .unwrap();
    assert!((p_m[0] - 5.0).abs() < 1e-3 && (p_m[1] - 3.0).abs() < 1e-3);

    let roundtrip = emb.meters_to_pose(&world, p_m, 0.0).unwrap();
    assert_eq!(roundtrip.cell, room.at(2, 1));

    // Upward ray in an open-sky cell hits Surf::Sky!
    let sky_hit = march(&world, room.at(1, 1), [0.5, 0.5, 0.8], [0.0, 0.0, 1.0], 20.0, 16);
    assert_eq!(sky_hit.surf, Surf::Sky);
}

#[test]
fn five_right_turns_cone_pillar_is_non_euclidean_and_walkable() {
    // Build a 5-sheeted cone around a central pillar: 5 quadrants (2x2 L-corners -> 5 cells around 1 vertex).
    // Even simpler: 5 square cells arranged around their SW corner (corner 3: edge 3 south, edge 2 west)!
    // Wait: around corner 3 (x=0, y=0): going CCW from corner 3 crosses edge 3 (south, start corner 3)?
    // Let's check: EDGE_A[0]=(1,0) SE, EDGE_A[1]=(1,1) NE, EDGE_A[2]=(0,1) NW, EDGE_A[3]=(0,0) SW!
    // In cell i, corner 3 (SW) touches edge 3 (south, from (0,0) to (1,0)) and edge 2 (west, from (0,1) to (0,0)).
    // If we glue cell i's edge 3 (south) to cell (i+1)%5's edge 2 (west), then walking around corner 3 takes 5 turns!
    let mut b = WorldBuilder::new();
    let cells: Vec<_> = (0..5).map(|_| b.add_cell()).collect();
    for i in 0..5 {
        b.link(cells[i], 3, cells[(i + 1) % 5], 2, EdgeKind::Open);
    }
    b.pillar(cells[0], 3);
    b.set_kind(cells[2], 0, EdgeKind::Exit);

    let meta = LevelMeta {
        name: "Cone-5".into(),
        geometry_mode: GeometryMode::NonEuclidean,
        spawn: Pose::new(cells[0], 0.5, 0.5, 0.0),
        exits: vec![(cells[2], 0)],
        ..LevelMeta::default()
    };
    let world = b.finish(meta);
    let rep = validate(&world);
    assert!(rep.ok(), "errors: {:?}", rep.errors);
    assert!(!rep.stats.is_strictly_euclidean);
    assert_eq!(rep.stats.odd_corners[1], 1); // One 5-cell impossible corner!

    let (ring, closed) = vertex_ring(&world, cells[0], 3);
    assert!(closed);
    assert_eq!(ring.len(), 5);

    // Walk around the central pillar making 5 explicit 90-degree right turns:
    // 4 right turns land in cell 4; the 5th right turn returns to cell 0!
    let body = Body {
        radius: BODY_R,
        height: BODY_H,
    };
    let mut cell = cells[0];
    let mut pos = [0.55f32, 0.55f32];
    let mut dir = [0.0f32, -1.0f32]; // start facing South toward edge 3
    for step in 0..5 {
        // Cross edge 3 into the next sheet around the cone-5 pillar
        let m = try_move(&world, cell, pos, dir, body);
        cell = m.cell;
        pos = m.p;
        let fwd = m.xf.dir(dir);
        // Step 0.10 forward to re-center at (0.55, 0.55), then make a 90-degree right turn (CW)!
        let recenter = try_move(&world, cell, pos, [fwd[0] * 0.10, fwd[1] * 0.10], body);
        cell = recenter.cell;
        pos = recenter.p;
        let fwd2 = recenter.xf.dir(fwd);
        dir = [fwd2[1], -fwd2[0]];
        if step < 4 {
            assert_ne!(cell, cells[0], "returned too early on right turn {}", step + 1);
        }
    }
    assert_eq!(cell, cells[0], "5th right turn around cone-5 must return to cell 0");
}

#[test]
fn mobius_mirror_blueprint_compiles_and_flips_handedness() {
    let bp = LevelBlueprint {
        name: "Mobius Corridor Test".into(),
        geometry_mode: GeometryMode::NonEuclidean,
        seed: 7,
        unit_meters: 2.0,
        post_profile: Default::default(),
        sky: Default::default(),
        fog_color: [0.03, 0.03, 0.04],
        fog_density: 0.04,
        light_color: [1.0, 0.95, 0.85],
        spawn: RoomPoseBlueprint {
            room: "hall".into(),
            x: 1.5,
            y: 0.5,
            yaw_deg: 0.0,
        },
        rooms: vec![RoomBlueprint {
            id: "hall".into(),
            width: 3,
            depth: 1,
            floor_z: 0.0,
            ceil_z: CEIL,
            floor_mat: "carpet".into(),
            wall_mat: "wallpaper".into(),
            ceil_mat: "ceil_tile".into(),
            open_sky: false,
            light_every: 1,
            zone: 0,
            pillars: vec![],
            props: vec![],
            decals: vec![],
        }],
        connections: vec![ConnectionBlueprint {
            from_room: "hall".into(),
            from_side: CardinalSide::East,
            from_offset: 0,
            to_room: "hall".into(),
            to_side: CardinalSide::West,
            to_offset: 0,
            length: 1,
            kind: EdgeKind::Open,
            flip: true,
            dz: 0.0,
            one_way: false,
            visuals: None,
        }],
        exits: vec![ExitBlueprint {
            room: "hall".into(),
            side: CardinalSide::North,
            offset: 1,
            exit_sign: true,
            visuals: None,
        }],
        signs: vec![],
        showcases: vec![],
        actors: vec![],
        npcs: vec![],
        lights: vec![],
        triggers: vec![],
        doors: vec![],
        force_fields: vec![],
        constraints: vec![],
        void: Default::default(),
        rules: vec![],
    };

    let toml_text = bp.to_toml_string().unwrap();
    let parsed = LevelBlueprint::from_toml_str(&toml_text).unwrap();
    let world = parsed.compile().unwrap();
    let rep = validate(&world);
    assert!(rep.ok(), "blueprint errors: {:?}", rep.errors);
    assert_eq!(rep.stats.flips, 2);
}
