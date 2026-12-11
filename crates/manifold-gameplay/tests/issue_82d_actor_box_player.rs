//! A level actor whose `[actors.physics] half_extents` make a box collider (turned with the
//! actor's yaw) meets the player in a running session over the box's real footprint: the player
//! is not moved beside its long face, is pushed out to the long face from inside, and to the end
//! face along it (#82).

use manifold_assets::{AssetRegistry, CoordSpace, MeshAsset, MeshNode, PartBuilder};
use manifold_core::LevelBlueprint;
use manifold_core::consts::BODY_R;
use manifold_core::view::PostProfile;
use manifold_core::world::{CellId, Pose};
use manifold_gameplay::{GameSession, PlayerInput};
use manifold_physics::rigid::ColliderShape;

const DT: f32 = 1.0 / 60.0;
const TOL: f32 = 0.02;
/// Half length (along the actor's facing) and half width of the box.
const HALF_LEN: f32 = 0.9;
const HALF_W: f32 = 0.25;

const LEVEL: &str = r#"
name = "actor box"
geometry_mode = "euclidean"
[spawn]
room = "a"
x = 0.5
y = 0.5
[[rooms]]
id = "a"
width = 6
depth = 6
[[actors]]
id = "hedge"
archetype = "static_prop"
room = "a"
x = 2.5
y = 2.5
yaw_deg = 90.0
mesh_asset = "test_bench"
[actors.physics]
half_extents = [0.9, 0.25, 0.4]
"#;

/// The starter registry plus `test_bench`, a mesh made here that is not in the pushable list.
fn assets() -> AssetRegistry {
    let mut reg = AssetRegistry::builtin_starter();
    let mut pb = PartBuilder::new(0);
    pb.add_box([-0.4, -0.15, 0.0], [0.4, 0.15, 0.4], [0.5, 0.4, 0.3, 1.0], 0.6, 0.0);
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    let bench = MeshAsset::finish_full(
        "test_bench",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        vec![],
        vec![],
        0.8,
    );
    reg.add_mesh(bench, false).unwrap();
    reg
}

/// The session, the hedge's cell and its east and north neighbours.
fn session() -> (GameSession, CellId, CellId, CellId) {
    let world = LevelBlueprint::from_toml_str(LEVEL).unwrap().compile().unwrap();
    let s = GameSession::new(world, assets(), PostProfile::CleanModern);
    assert!(s.setup_warnings.is_empty(), "{:?}", s.setup_warnings);
    let hedge = s.actors.iter().find(|a| a.id == "hedge").expect("the hedge is spawned");
    assert_eq!((hedge.pose.x, hedge.pose.y), (0.5, 0.5), "the hedge stands at its cell's centre");
    let body = s.physics.bodies.iter().find(|b| Some(b.id) == hedge.body_id).expect("the hedge has a body");
    assert_eq!(body.shape, ColliderShape::Box { half_extents: [HALF_LEN, HALF_W, 0.4] });
    let c = hedge.pose.cell;
    let (east, north) = (s.world.cell(c).edges[0].to, s.world.cell(c).edges[1].to);
    (s, c, east, north)
}

/// The player's offset from the hedge's centre, for a pose in the hedge's cell or the given
/// east / north neighbour (all of one flat, unrotated room).
fn offset(p: Pose, c: CellId, east: CellId, north: CellId) -> [f32; 2] {
    let base = if p.cell == c {
        [0.0, 0.0]
    } else if p.cell == east {
        [1.0, 0.0]
    } else if p.cell == north {
        [0.0, 1.0]
    } else {
        panic!("the player left the cells this test knows: {p:?}");
    };
    [base[0] + p.x - 0.5, base[1] + p.y - 0.5]
}

fn settle(s: &mut GameSession, pose: Pose) -> Pose {
    s.player.pose = pose;
    for _ in 0..10 {
        let _ = s.step(&PlayerInput::default(), DT);
    }
    s.player.pose
}

#[test]
fn actor_box_collider_meets_the_player_over_its_footprint() {
    let reach = HALF_W + BODY_R;
    assert!(0.6 > reach && 0.6 < HALF_LEN + BODY_R, "0.6 is inside the old disc but clear of the box");

    // 0.6 east, beside the long face: not moved (a disc of radius 0.9 would push it away).
    let (mut s, c, east, north) = session();
    let start = Pose::new(east, 0.1, 0.5, 0.0);
    let p = settle(&mut s, start);
    let o = offset(p, c, east, north);
    assert!((o[0] - 0.6).abs() < TOL && o[1].abs() < TOL, "beside the long face, moved to {o:?}");

    // 0.3 east, inside the box: pushed out to the long face, not to a disc's rim.
    let (mut s, c, east, north) = session();
    let p = settle(&mut s, Pose::new(c, 0.8, 0.5, 0.0));
    let o = offset(p, c, east, north);
    assert!(o[0] >= reach - TOL && o[0] <= reach + 0.05, "0.3 across pushed to {o:?} (long face at {reach})");
    assert!(o[1].abs() < TOL, "{o:?}");

    // 1.0 north, along the turned box: pushed out to the end face.
    let (mut s, c, east, north) = session();
    let p = settle(&mut s, Pose::new(north, 0.5, 0.5, 0.0));
    let o = offset(p, c, east, north);
    assert!(o[1] >= HALF_LEN + BODY_R - TOL, "1.0 along pushed to {o:?}");
    assert!(o[0].abs() < TOL, "{o:?}");
}
