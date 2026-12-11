//! Interactable actors are reached within their own `interact_radius` and only with a clear line
//! from the player's eye; an opt-in gaze rule picks the target looked at (#64).

use manifold_assets::AssetRegistry;
use manifold_core::LevelBlueprint;
use manifold_core::builder::{Patch, WorldBuilder};
use manifold_core::consts::mat;
use manifold_core::view::PostProfile;
use manifold_core::world::{ActorSpawnDef, CellId, EdgeKind, LevelMeta, Pose};
use manifold_gameplay::{
    Actor, DEFAULT_ACTOR_INTERACT_RADIUS, GameEvent, GameSession, INTERACT_GAZE_MAX_ANGLE,
    PlayerInput,
};

const DT: f32 = 1.0 / 60.0;

fn session(world: manifold_core::world::World) -> GameSession {
    GameSession::new(world, AssetRegistry::builtin_starter(), PostProfile::CleanModern)
}

/// An open-sky room of `w` x `h` cells with the player at global `(x, y)` (cells from the
/// room's south-west corner) facing `yaw`.
fn open_room(w: u32, h: u32, x: f32, y: f32, yaw: f32) -> (GameSession, Patch) {
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(w, h, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    let world = b.finish(LevelMeta {
        spawn: global_pose(&r, x, y, yaw),
        ..LevelMeta::default()
    });
    (session(world), r)
}

/// Pose at global room coordinates `(x, y)`.
fn global_pose(r: &Patch, x: f32, y: f32, yaw: f32) -> Pose {
    let (cx, cy) = (x.floor(), y.floor());
    Pose::new(r.at(cx as u32, cy as u32), x - cx, y - cy, yaw)
}

/// A body-less pickup (so nothing pushes the player and the distances stay exact).
fn pickup(
    s: &mut GameSession,
    id: &str,
    pose: Pose,
    z_offset: f32,
    radius: Option<f32>,
) {
    let mut def = ActorSpawnDef::new(id, "static_prop", pose);
    def.tag = Some("pickup".into());
    def.z_offset = z_offset;
    def.interact_radius = radius;
    s.spawn_actor(Actor::from_spawn_def(&def));
}

/// One frame without input; the label of player 0's interaction prompt.
fn prompt(s: &mut GameSession) -> Option<String> {
    s.step(&PlayerInput::default(), DT);
    s.nearby_prompt.as_ref().map(|p| p.label.clone())
}

/// Press interact once; the ids of the actors it interacted with.
fn interact(s: &mut GameSession) -> Vec<String> {
    let out = s.step(
        &PlayerInput {
            interact: true,
            ..PlayerInput::default()
        },
        DT,
    );
    out.events
        .iter()
        .filter_map(|e| match e {
            GameEvent::ActorInteracted { actor_id, .. } => Some(actor_id.clone()),
            _ => None,
        })
        .collect()
}

fn names(label: &Option<String>, id: &str) -> bool {
    label.as_deref().is_some_and(|l| l.contains(id))
}

/// Three one-cell rooms in an L: A, N north of A, B east of N. A's east edge is a wall, so B is
/// two steps from A (through N). Returns the session (player in A at `player`) and A, B.
fn l_layout(player: [f32; 2]) -> (GameSession, CellId, CellId) {
    let mut b = WorldBuilder::new();
    let room = |b: &mut WorldBuilder| {
        b.euclidean_room(1, 1, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0)
            .at(0, 0)
    };
    let a = room(&mut b);
    let n = room(&mut b);
    let bb = room(&mut b);
    b.link(a, 1, n, 3, EdgeKind::Open);
    b.link(n, 0, bb, 2, EdgeKind::Open);
    let world = b.finish(LevelMeta {
        spawn: Pose::new(a, player[0], player[1], 0.0),
        ..LevelMeta::default()
    });
    (session(world), a, bb)
}

#[test]
fn pickup_behind_a_wall_is_not_collected() {
    // Player in A at (0.7, 0.3); the pickup in B at local (0.3, 0.2) is at (1.3, 1.2) in A's
    // chart. The straight line meets x = 0.94 (A's east wall face) at y = 0.66 < 1: through the
    // wall.
    let player = [0.7, 0.3];
    let item = [1.3_f32, 1.2_f32];
    let d = (item[0] - player[0]).hypot(item[1] - player[1]);
    assert!(
        d <= DEFAULT_ACTOR_INTERACT_RADIUS,
        "the pickup must be within the old fixed reach for this test to mean anything: {d}"
    );

    let (mut s, _a, b) = l_layout(player);
    pickup(&mut s, "corner", Pose::new(b, 0.3, 0.2, 0.0), 0.0, None);
    let label = prompt(&mut s);
    assert_eq!(label, None, "no prompt for a pickup behind a wall");
    let got = interact(&mut s);
    assert!(got.is_empty(), "collected through the wall: {got:?}");
    assert!(!s.collected_items.contains("corner"));

    // The same offset in an open room: prompted and collected.
    let (mut s, r) = open_room(2, 2, player[0], player[1], 0.0);
    pickup(&mut s, "corner", global_pose(&r, item[0], item[1], 0.0), 0.0, None);
    assert!(names(&prompt(&mut s), "corner"), "prompted in the open");
    assert_eq!(interact(&mut s), vec!["corner".to_string()]);
    assert!(s.collected_items.contains("corner"));
}

/// Player 0 at (2.5, 2.5) of a 5x5 room facing `yaw`; pickup `g` 1.0 cells away at -0.2 rad
/// and `n` 0.7 cells away at +0.5 rad, both lifted to eye height (0.82 = 0.57 + the 0.25 aim
/// point) so the angles are in the horizontal plane.
fn gaze_scene(yaw: f32, gaze: bool) -> (GameSession, Patch) {
    let (mut s, r) = open_room(5, 5, 2.5, 2.5, yaw);
    s.interact_by_gaze = gaze;
    let lift = manifold_core::consts::EYE - 0.25;
    let at = |d: f32, a: f32| global_pose(&r, 2.5 + d * a.cos(), 2.5 + d * a.sin(), 0.0);
    pickup(&mut s, "gazed", at(1.0, -0.2), lift, None);
    pickup(&mut s, "nearer", at(0.7, 0.5), lift, None);
    (s, r)
}

#[test]
fn gaze_picks_the_target_looked_at() {
    assert_eq!(INTERACT_GAZE_MAX_ANGLE, 0.6);

    // Gaze on, looking along yaw 0: the gazed one (0.2 rad off) wins over the nearer one (0.5).
    let (mut s, _) = gaze_scene(0.0, true);
    let label = prompt(&mut s);
    assert!(names(&label, "gazed"), "gaze prompt: {label:?}");
    assert_eq!(interact(&mut s), vec!["gazed".to_string()]);

    // Turned 1 rad away (0.8 and 1.5 rad off): nothing.
    let (mut s, _) = gaze_scene(-1.0, true);
    assert_eq!(prompt(&mut s), None);
    assert!(interact(&mut s).is_empty());

    // Gaze off: nearest first, as before.
    let (mut s, _) = gaze_scene(0.0, false);
    let label = prompt(&mut s);
    assert!(names(&label, "nearer"), "nearest prompt: {label:?}");
    assert_eq!(interact(&mut s), vec!["nearer".to_string()]);

    // A guest at (2.5, 1.7) looking at `gazed` while player 0 looks at `nearer`: each prompt
    // follows its own player's view.
    let (mut s, r) = gaze_scene(0.5, true);
    let g = global_pose(&r, 2.5, 1.7, 0.0);
    let gazed = [2.5 + 1.0 * (-0.2f32).cos(), 2.5 + 1.0 * (-0.2f32).sin()];
    let guest_yaw = (gazed[1] - 1.7).atan2(gazed[0] - 2.5);
    s.add_guest(Pose { yaw: guest_yaw, ..g }).unwrap();
    s.step_players(&[PlayerInput::default(), PlayerInput::default()], DT);
    let p0 = s.nearby_prompt.as_ref().map(|p| p.label.clone());
    let p1 = s.guest_prompts[0].as_ref().map(|p| p.label.clone());
    assert!(names(&p0, "nearer"), "player 0's prompt: {p0:?}");
    assert!(names(&p1, "gazed"), "the guest's prompt: {p1:?}");
    // The guest's press takes what the guest looks at.
    let press = PlayerInput {
        interact: true,
        ..PlayerInput::default()
    };
    let out = s.step_players(&[PlayerInput::default(), press], DT);
    let got: Vec<(&str, Option<usize>)> = out
        .events
        .iter()
        .zip(&out.event_players)
        .filter_map(|(e, p)| match e {
            GameEvent::ActorInteracted { actor_id, .. } => Some((actor_id.as_str(), *p)),
            _ => None,
        })
        .collect();
    assert_eq!(got, vec![("gazed", Some(1))]);
}

#[test]
fn per_actor_radius_is_used() {
    // Player at (1.4, 1.5) of a 7x3 room facing east; one pickup `d` cells east.
    let check = |radius: Option<f32>, d: f32| -> (bool, bool) {
        let (mut s, r) = open_room(7, 3, 1.4, 1.5, 0.0);
        pickup(&mut s, "item", global_pose(&r, 1.4 + d, 1.5, 0.0), 0.0, radius);
        let prompted = names(&prompt(&mut s), "item");
        let collected = interact(&mut s) == vec!["item".to_string()];
        (prompted, collected)
    };
    assert_eq!(check(Some(0.5), 1.0), (false, false), "0.5 refuses at 1.0");
    assert_eq!(check(Some(0.5), 0.4), (true, true), "0.5 accepts at 0.4");
    assert_eq!(check(Some(3.0), 2.5), (true, true), "3.0 accepts at 2.5");
    assert_eq!(check(None, 2.5), (false, false), "the default refuses at 2.5");

    // Bad radii fall back to the default.
    for bad in [-1.0, 0.0, f32::NAN, f32::INFINITY] {
        let mut def = ActorSpawnDef::new("x", "static_prop", Pose::new(0, 0.5, 0.5, 0.0));
        def.interact_radius = Some(bad);
        assert_eq!(
            Actor::from_spawn_def(&def).interact_radius,
            DEFAULT_ACTOR_INTERACT_RADIUS,
            "interact_radius = {bad}"
        );
    }
    let mut def = ActorSpawnDef::new("x", "static_prop", Pose::new(0, 0.5, 0.5, 0.0));
    def.interact_radius = Some(2.0);
    assert_eq!(Actor::from_spawn_def(&def).interact_radius, 2.0);
}

#[test]
fn blueprint_key_reaches_the_actor() {
    let src = r#"
name = "reach"
geometry_mode = "euclidean"
[spawn]
room = "a"
x = 0.5
y = 0.5
[[rooms]]
id = "a"
width = 4
depth = 1
[[actors]]
id = "far_reach"
archetype = "static_prop"
room = "a"
x = 2.5
y = 0.5
tag = "pickup"
interact_radius = 2.5
[[actors]]
id = "plain"
archetype = "static_prop"
room = "a"
x = 3.5
y = 0.5
tag = "pickup"
"#;
    let bp = LevelBlueprint::from_toml_str(src).expect("the blueprint parses");
    let world = bp.compile().expect("the blueprint compiles");
    assert_eq!(world.meta.actors[0].interact_radius, Some(2.5));
    assert_eq!(world.meta.actors[1].interact_radius, None);
    // Written back only when set.
    let toml = bp.to_toml_string().expect("the blueprint serialises");
    assert_eq!(toml.matches("interact_radius").count(), 1, "{toml}");

    let s = session(world);
    let radius = |id: &str| s.actors.iter().find(|a| a.id == id).unwrap().interact_radius;
    assert_eq!(radius("far_reach"), 2.5);
    assert_eq!(radius("plain"), DEFAULT_ACTOR_INTERACT_RADIUS);
}

#[test]
fn pickup_across_a_mirrored_lifted_seam_is_reached() {
    // Room A's east edge glued to room C's west edge mirrored and 0.3 cells up; the pickup is
    // 0.7-0.75 cells from the player, in plain view through the seam.
    let build = |glued: bool| {
        let mut b = WorldBuilder::new();
        let a = b
            .euclidean_room(1, 1, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0)
            .at(0, 0);
        let c = b
            .euclidean_room(1, 1, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0)
            .at(0, 0);
        if glued {
            b.link_ex(a, 0, c, 2, EdgeKind::Open, true, 0.3);
        }
        let world = b.finish(LevelMeta {
            spawn: Pose::new(a, 0.6, 0.5, 0.0),
            ..LevelMeta::default()
        });
        let mut s = session(world);
        pickup(&mut s, "beyond", Pose::new(c, 0.3, 0.3, 0.0), 0.0, None);
        s
    };
    let mut s = build(true);
    assert!(names(&prompt(&mut s), "beyond"));
    assert_eq!(interact(&mut s), vec!["beyond".to_string()]);
    // Without the seam the pickup is in an unconnected room: nothing.
    let mut s = build(false);
    assert_eq!(prompt(&mut s), None);
    assert!(interact(&mut s).is_empty());
}

#[test]
fn default_is_unchanged_in_the_open() {
    assert_eq!(DEFAULT_ACTOR_INTERACT_RADIUS, 1.65);
    let (mut s, r) = open_room(5, 3, 1.2, 1.5, 0.0);
    pickup(&mut s, "item", global_pose(&r, 2.8, 1.5, 0.0), 0.0, None);
    assert!(names(&prompt(&mut s), "item"));
    assert_eq!(interact(&mut s), vec!["item".to_string()]);
}
