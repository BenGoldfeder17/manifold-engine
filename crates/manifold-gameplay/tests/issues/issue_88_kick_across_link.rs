//! Issue #88 follow-up: rays now strike a body where it reaches over a cell edge or a link, so a
//! prop centred across a turned or mirrored link can be kicked (throw) from the cell it reaches
//! into without the aim crossing the link. The kick must push it along the aim carried into the
//! prop's own chart, not along the aim as written in the kicker's chart.

use std::f32::consts::FRAC_PI_2;

use manifold_assets::AssetRegistry;
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::topo::xf_of;
use manifold_core::view::PostProfile;
use manifold_core::world::{EdgeKind, GeometryMode, LevelMeta, Pose};
use manifold_gameplay::{GameSession, PlayerInput};
use manifold_physics::{ColliderShape, RigidBody};

const DT: f32 = 1.0 / 60.0;

#[test]
fn a_prop_kicked_from_across_a_turned_link_flies_along_the_aim() {
    // Room A (2 x 1) whose east edge leads onto an edge of room B (1 x 1): turned, mirrored and
    // both.
    for (to_edge, flip) in [(3u8, false), (1, false), (2, true), (3, true)] {
        let mut b = WorldBuilder::new();
        let a = b.euclidean_room(2, 1, 0.0, 3.0, mat::CONCRETE, mat::BRICK, mat::CEIL_TILE, false, 0);
        let bp = b.euclidean_room(1, 1, 0.0, 3.0, mat::CONCRETE, mat::BRICK, mat::CEIL_TILE, false, 0);
        let (qa, bc) = (a.at(1, 0), bp.at(0, 0));
        b.link_ex(qa, 0, bc, to_edge, EdgeKind::Open, flip, 0.0);
        // The player in A's east cell by the link, looking north (+y in A's chart).
        let spawn = Pose::new(qa, 0.95, 0.22, FRAC_PI_2);
        let world = b.finish(LevelMeta { geometry_mode: GeometryMode::NonEuclidean, spawn, ..LevelMeta::default() });
        let link = format!("link to edge {to_edge}, mirror {flip}");

        let mut s = GameSession::new(world, AssetRegistry::builtin_starter(), PostProfile::CleanModern);
        assert!(s.physics.bodies.is_empty(), "{link}: a bare level has no bodies");
        {
            let p = s.player_mut(0);
            p.pose = spawn;
            p.pitch = 0.0;
            p.phys.z = 0.0;
            p.phys.vel = [0.0; 3];
            p.phys.grounded = true;
        }
        // A crate centred in B that, seen from A, lies along x at (1.1, 0.5): it reaches 0.1 into
        // A, across the player's line of sight, and the aim never crosses the link.
        let over = xf_of(0, &s.world.cell(qa).edges[0]);
        let at_b = over.point([1.1, 0.5]);
        let shape = ColliderShape::Box { half_extents: [0.2, 0.05, 0.6] };
        let pose = Pose::new(bc, at_b[0], at_b[1], over.yaw(0.0));
        let crate_id = s.physics.add_body(RigidBody::dynamic_prop(0, None, pose, 0.0, shape, 15.0, 0.2));

        s.step(&PlayerInput { throw_prop: true, ..PlayerInput::default() }, DT);

        assert!(!s.physics.bodies.iter().any(|b| b.tag == "bouncy_orb"), "{link}: the throw kicked, no orb");
        let body = s.physics.body(crate_id).expect("the crate is still there");
        assert_eq!(body.pose.cell, bc, "{link}");
        let v = [body.vel[0], body.vel[1]];
        let speed = v[0].hypot(v[1]);
        // The aim (+y in A's chart) as B's chart writes it.
        let aim = over.dir([0.0, 1.0]);
        assert!(speed > 0.5, "{link}: the crate was kicked: {:?}", body.vel);
        assert!(
            (v[0] * aim[0] + v[1] * aim[1]) / speed > 0.99,
            "{link}: the crate flies along the aim {aim:?}, not {v:?}"
        );
    }
}
