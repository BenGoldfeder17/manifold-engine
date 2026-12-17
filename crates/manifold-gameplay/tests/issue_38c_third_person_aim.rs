//! Playing in third person (issue #38): the crosshair aims. Shots, throws, interaction,
//! `portal_target`, gaze targeting and prompts go where the screen centre of the third-person
//! camera points (the eye turned toward the point under the crosshair), through portals and
//! mirrored seams; cover between the eye and that point stops the shot; the flashlight becomes a
//! spot light at the character. First person and game cameras aim from the eye as before; movement,
//! the HUD and the listener are unchanged.

use std::f32::consts::{FRAC_PI_2, PI};

use manifold_assets::AssetRegistry;
use manifold_core::builder::{Patch, WorldBuilder};
use manifold_core::consts::{EYE, mat};
use manifold_core::march::{Hit, Surf, march};
use manifold_core::view::{Camera, PostProfile};
use manifold_core::world::{ActorSpawnDef, CellId, EdgeKind, LevelMeta, Pose, World};
use manifold_gameplay::{GameEvent, GameSession, PlayerInput, THIRD_PERSON_AIM_RANGE, ViewMode};
use manifold_physics::{ColliderShape, RigidBody};
use manifold_ui::UiSettingsSnapshot;

const DT: f32 = 1.0 / 60.0;

fn room(b: &mut WorldBuilder, w: u32, h: u32, ceil: f32) -> Patch {
    b.euclidean_room(w, h, 0.0, ceil, mat::CONCRETE, mat::BRICK, mat::CEIL_TILE, false, 0)
}

fn session(b: WorldBuilder, spawn: Pose) -> GameSession {
    let world = b.finish(LevelMeta { spawn, ..LevelMeta::default() });
    GameSession::new(world, AssetRegistry::builtin_starter(), PostProfile::CleanModern)
}

/// Stand player `i` at `pose`, feet on the floor, at rest, looking at `pitch`.
fn place(s: &mut GameSession, i: usize, pose: Pose, pitch: f32) {
    let z = s.world.cell(pose.cell).floor.at(pose.x, pose.y);
    let p = s.player_mut(i);
    p.pose = pose;
    p.pitch = pitch;
    p.phys.z = z;
    p.phys.vel = [0.0; 3];
    p.phys.grounded = true;
}

fn idle() -> PlayerInput {
    PlayerInput::default()
}

/// Every player idle for one step.
fn idle_step(s: &mut GameSession) {
    let inputs = vec![idle(); s.player_count()];
    s.step_players(&inputs, DT);
}

/// Player `i` in third person, snapped fully out, one idle step (nobody moves).
fn third_person_now(s: &mut GameSession, i: usize) {
    assert!(s.set_view_mode(i, ViewMode::ThirdPerson));
    s.player_mut(i).snap_view();
    let poses: Vec<Pose> = (0..s.player_count()).map(|k| s.player(k).pose).collect();
    idle_step(s);
    for (k, pose) in poses.into_iter().enumerate() {
        assert_eq!(s.player(k).pose, pose, "player {k} did not move");
    }
    assert!(s.third_person_active(i));
}

fn near(a: f32, b: f32, tol: f32, what: &str) {
    assert!((a - b).abs() <= tol, "{what}: {a} vs {b} (tolerance {tol})");
}

fn near3(a: [f32; 3], b: [f32; 3], tol: f32, what: &str) {
    for k in 0..3 {
        assert!((a[k] - b[k]).abs() <= tol, "{what}: {a:?} vs {b:?} (tolerance {tol})");
    }
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn dist(a: [f32; 3], b: [f32; 3]) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

/// Angle between two unit vectors.
fn angle(a: [f32; 3], b: [f32; 3]) -> f32 {
    dot(a, b).clamp(-1.0, 1.0).acos()
}

fn hit_from(world: &World, cell: CellId, pos: [f32; 3], dir: [f32; 3]) -> Hit {
    march(world, cell, pos, dir, 64.0, 256)
}

fn hit_along(world: &World, cam: &Camera) -> Hit {
    hit_from(world, cam.cell, cam.pos, cam.basis().0)
}

/// What the screen centre of view `i` shows (the crosshair's point).
fn crosshair_hit(s: &GameSession, i: usize) -> Hit {
    hit_along(&s.world, &s.view_camera(i))
}

/// Where player `i`'s own look line (the eye camera's forward) meets a surface.
fn look_hit(s: &GameSession, i: usize) -> Hit {
    hit_along(&s.world, &s.player(i).camera(&s.world))
}

/// Two hits on the same surface point: same cell, positions within `tol`.
fn same_point(a: &Hit, b: &Hit, tol: f32, what: &str) {
    assert!(a.surf != Surf::Miss && b.surf != Surf::Miss, "{what}: {a:?} / {b:?}");
    assert_eq!(a.cell, b.cell, "{what}: cell ({a:?} vs {b:?})");
    assert!(dist(a.pos, b.pos) <= tol, "{what}: {:?} vs {:?} (tolerance {tol})", a.pos, b.pos);
}

/// A position in `p`'s plain grid (all charts aligned): cell `(x, y)` + local position.
fn global(p: &Patch, cell: CellId, pos: [f32; 3]) -> [f32; 3] {
    assert!(p.contains(cell), "cell {cell} is not in the patch");
    let k = cell - p.base;
    [(k % p.w) as f32 + pos[0], (k / p.w) as f32 + pos[1], pos[2]]
}

/// Press fire once; the `WeaponFired` event's cell, muzzle position and direction.
fn fire(s: &mut GameSession) -> (CellId, [f32; 3], [f32; 3]) {
    let out = s.step(&PlayerInput { fire: true, fire_held: true, ..PlayerInput::default() }, DT);
    out.events
        .iter()
        .find_map(|e| match e {
            GameEvent::WeaponFired { cell, pos, dir, .. } => Some((*cell, *pos, *dir)),
            _ => None,
        })
        .expect("the weapon fired")
}

/// Corridor of 8 x 1 cells (ceiling 1.6); player 0 in `at(x, 0)` at (`px`, 0.5) facing east at
/// `pitch`, in third person.
fn corridor_at(x: u32, px: f32, pitch: f32) -> (GameSession, Patch) {
    let mut b = WorldBuilder::new();
    let c = room(&mut b, 8, 1, 1.6);
    let spawn = Pose::new(c.at(x, 0), px, 0.5, 0.0);
    let mut s = session(b, spawn);
    place(&mut s, 0, spawn, pitch);
    third_person_now(&mut s, 0);
    (s, c)
}

fn corridor(pitch: f32) -> (GameSession, Patch) {
    corridor_at(0, 0.5, pitch)
}

/// Corridor C1 (4 x 1) whose east end leads into C2: a 1 x 6 corridor entered at its south end
/// (a quarter-turn portal), or with `mirrored` a 6 x 1 corridor entered at its west end through
/// a mirrored seam. Player 0 in `C1.at(0,0)` at (0.5, 0.5) facing east, pitch 0, third person.
fn portal_corridor(mirrored: bool) -> (GameSession, Patch, Patch) {
    let mut b = WorldBuilder::new();
    let c1 = room(&mut b, 4, 1, 1.6);
    let c2 = if mirrored { room(&mut b, 6, 1, 1.6) } else { room(&mut b, 1, 6, 1.6) };
    if mirrored {
        b.link_ex(c1.at(3, 0), 0, c2.at(0, 0), 2, EdgeKind::Open, true, 0.0);
    } else {
        b.link(c1.at(3, 0), 0, c2.at(0, 0), 3, EdgeKind::Open);
    }
    let spawn = Pose::new(c1.at(0, 0), 0.5, 0.5, 0.0);
    let mut s = session(b, spawn);
    place(&mut s, 0, spawn, 0.0);
    third_person_now(&mut s, 0);
    (s, c1, c2)
}

#[test]
fn shots_land_where_the_crosshair_points() {
    assert_eq!(THIRD_PERSON_AIM_RANGE, 64.0);
    for pitch in [0.0, 0.25, -0.25] {
        let what = format!("pitch {pitch}");
        let (mut s, c) = corridor(pitch);
        let aim = s.aim_camera(0);
        assert_eq!(aim.cell, s.player.pose.cell, "{what}: the aim camera is at the eye");
        near3(aim.pos, s.player.eye_pos(), 0.0, &format!("{what}: aim pos is the eye"));
        let h_cross = crosshair_hit(&s, 0);
        let h_look = look_hit(&s, 0);

        let (cell, pos, dir) = fire(&mut s);
        let f = aim.basis().0;
        near3(dir, f, 1.0e-5, &format!("{what}: the shot flies along the aim"));
        assert_eq!(cell, aim.cell, "{what}: the shot starts in the eye's cell");
        let muzzle = [
            (aim.pos[0] + dir[0] * 0.18).clamp(0.02, 0.98),
            (aim.pos[1] + dir[1] * 0.18).clamp(0.02, 0.98),
            aim.pos[2] + dir[2] * 0.18 - 0.06,
        ];
        near3(pos, muzzle, 1.0e-4, &format!("{what}: the shot leaves the muzzle by the eye"));

        // From the eye along the shot's direction: the crosshair's point.
        let h_shot = hit_from(&s.world, aim.cell, aim.pos, dir);
        same_point(&h_shot, &h_cross, 0.01, &format!("{what}: shot line vs crosshair"));

        // The eye's own look line lands elsewhere (what the shot did before).
        let apart = dist(global(&c, h_look.cell, h_look.pos), global(&c, h_cross.cell, h_cross.pos));
        assert!(apart >= 0.15, "{what}: the look line lands {apart} from the crosshair's point");
    }
}

#[test]
fn aim_follows_the_crosshair_through_a_portal_and_a_mirror() {
    for mirrored in [false, true] {
        let what = if mirrored { "mirrored seam" } else { "quarter-turn portal" };
        let (s, _c1, c2) = portal_corridor(mirrored);
        let h_cross = crosshair_hit(&s, 0);
        assert!(c2.contains(h_cross.cell), "{what}: the crosshair shows C2 ({h_cross:?})");
        let aim = s.aim_camera(0);
        let h_shot = hit_along(&s.world, &aim);
        same_point(&h_shot, &h_cross, 0.01, what);
        assert_eq!(h_shot.mirrored, mirrored, "{what}: the shot line crosses the seam");
        // The look line meets C2's far wall about 0.3 cells to the side.
        let h_look = look_hit(&s, 0);
        assert_eq!(h_look.cell, h_cross.cell, "{what}");
        assert!(dist(h_look.pos, h_cross.pos) > 0.15, "{what}: {h_look:?} vs {h_cross:?}");
    }
}

#[test]
fn aim_stops_at_a_body_in_front_of_a_far_wall() {
    let (mut s, c) = corridor(0.0);
    let fc = s.player.third_person_camera(&s.world).expect("third-person camera");
    // A thin post on the camera's centre ray, 3 cells past the pivot, from the floor to 1.4
    // (under the 1.6 ceiling, above the pivot's height).
    let pivot = global(&c, fc.pivot_cell, fc.pivot_pos);
    let axis = [pivot[0] + 3.0, pivot[1]];
    // The wall half a cell behind lowers the pivot (framing in tight spaces); the post still
    // reaches well above it.
    assert!(fc.pivot_pos[2] > 0.2 && fc.pivot_pos[2] < 1.2, "pivot height {}", fc.pivot_pos[2]);
    let cell = c.at(axis[0].floor() as u32, 0);
    let pose = Pose::new(cell, axis[0].fract(), axis[1], 0.0);
    let id = s.physics.add_body(RigidBody::static_hitbox(
        0,
        None,
        pose,
        0.0,
        ColliderShape::Cylinder { radius: 0.12, height: 1.4 },
    ));
    let hit = s
        .physics
        .cast_ray(&s.world, fc.pivot_cell, fc.pivot_pos, fc.pivot_dir, THIRD_PERSON_AIM_RANGE, None)
        .expect("the centre ray hits");
    assert_eq!(hit.body_id, Some(id), "the crosshair shows the post: {hit:?}");

    let aim = s.aim_camera(0);
    let f = aim.basis().0;
    let eye = global(&c, aim.cell, aim.pos);
    let k = (axis[0] - eye[0]) / f[0];
    let at = [eye[0] + f[0] * k, eye[1] + f[1] * k];
    let off = (at[0] - axis[0]).hypot(at[1] - axis[1]);
    assert!(off <= 0.05, "the aim line passes {off} from the post's axis (aim {aim:?})");
}

#[test]
fn cover_between_eye_and_target_stops_the_shot() {
    // An 8 x 2 room with a pillar (0.18 square) at the inner corner (6, 1). The player faces
    // east from (3.9, y0): the camera's centre ray runs 0.3 to the right (south) and reaches the
    // east wall 0.14 beside the pillar's centre; the eye's line to that point passes through the
    // pillar's centre, and the eye's look line passes 0.16 beside it (the old aim hit the wall).
    let mut b = WorldBuilder::new();
    let r = room(&mut b, 8, 2, 1.6);
    b.pillar(r.at(5, 0), 1);
    let target_x = 8.0 - manifold_core::consts::WALL_T;
    let y0 = 1.0 + 0.3 * (6.0 - 3.9) / (target_x - 3.9);
    let spawn = Pose::new(r.at(3, 1), 0.9, y0 - 1.0, 0.0);
    let mut s = session(b, spawn);
    place(&mut s, 0, spawn, 0.0);
    third_person_now(&mut s, 0);

    let fc = s.player.third_person_camera(&s.world).expect("third-person camera");
    let centre = s
        .physics
        .cast_ray(&s.world, fc.pivot_cell, fc.pivot_pos, fc.pivot_dir, THIRD_PERSON_AIM_RANGE, None)
        .expect("the centre ray hits");
    assert_eq!(centre.surf, Surf::Wall, "the crosshair passes the pillar: {centre:?}");
    let target = global(&r, centre.cell, centre.pos);
    near(target[0], target_x, 1.0e-3, "the crosshair's point is on the east wall");
    assert_eq!(look_hit(&s, 0).surf, Surf::Wall, "the eye's look line passes the pillar");

    let (cell, pos, dir) = fire(&mut s);
    let eye = s.player.eye_pos();
    let h = hit_from(&s.world, s.player.pose.cell, eye, dir);
    assert_eq!(h.surf, Surf::Pillar, "the eye's line to the target meets the pillar: {h:?}");
    let h = hit_from(&s.world, cell, pos, dir);
    assert_eq!(h.surf, Surf::Pillar, "so does the shot from the muzzle: {h:?}");
}

#[test]
fn throw_and_portal_target_follow_the_crosshair() {
    // A 2 x 1 room; the player in A at (0.8, 0.5) facing north. The crosshair (0.3 to the right)
    // is over B's north wall.
    let mut b = WorldBuilder::new();
    let r = room(&mut b, 2, 1, 2.0);
    let (a, bb) = (r.at(0, 0), r.at(1, 0));
    let spawn = Pose::new(a, 0.8, 0.5, FRAC_PI_2);
    let mut s = session(b, spawn);
    place(&mut s, 0, spawn, 0.0);
    idle_step(&mut s);
    assert_eq!(s.portal_target(2.0), Some((a, 1)), "first person: the wall in front of the eye");
    third_person_now(&mut s, 0);
    assert_eq!(s.portal_target(2.0), Some((bb, 1)), "third person: the wall under the crosshair");

    // Throw with no prop near (the north wall is 0.5 ahead): an orb along the aim.
    let aim = s.aim_camera(0);
    let look_yaw = s.player.pose.yaw;
    s.step(&PlayerInput { throw_prop: true, ..PlayerInput::default() }, DT);
    let orb = s.physics.bodies.iter().find(|b| b.tag == "bouncy_orb").expect("an orb was thrown");
    let v = [orb.vel[0], orb.vel[1]];
    let f = aim.basis().0;
    let (vl, fl) = (v[0].hypot(v[1]), f[0].hypot(f[1]));
    assert!(vl > 1.0e-3, "the orb moves: {v:?}");
    near(v[0] / vl, f[0] / fl, 1.0e-3, "orb heading x");
    near(v[1] / vl, f[1] / fl, 1.0e-3, "orb heading y");
    let aim_yaw = f[1].atan2(f[0]);
    assert!((aim_yaw - look_yaw).abs() > 0.02, "the aim differs from the look: {aim_yaw} vs {look_yaw}");
}

/// Player `i` at global `(x, y)` of `r` facing `yaw`, pitched so that the crosshair's ray meets
/// the plane 0.25 above the floor 1.2 cells ahead. Pickups `<cross>` where it does (0.3 to the
/// right) and `<eye>` where the eye's look line does (about 0.89 ahead).
fn gaze_pair(s: &mut GameSession, r: &Patch, i: usize, (x, y, yaw): (f32, f32, f32), names: (&str, &str)) {
    // Pivot 0.2 above the eye; both lines descend at the same pitch.
    let pitch = -((EYE + 0.2 - 0.25) / 1.2f32).atan();
    let eye_ahead = (EYE - 0.25) / (-pitch).tan();
    let at = |gx: f32, gy: f32| {
        let (cx, cy) = (gx.floor(), gy.floor());
        Pose::new(r.at(cx as u32, cy as u32), gx - cx, gy - cy, 0.0)
    };
    let (fwd, right) = ([yaw.cos(), yaw.sin()], [yaw.sin(), -yaw.cos()]);
    let mut pose = at(x, y);
    pose.yaw = yaw;
    place(s, i, pose, pitch);
    let cross = at(x + fwd[0] * 1.2 + right[0] * 0.3, y + fwd[1] * 1.2 + right[1] * 0.3);
    let eye = at(x + fwd[0] * eye_ahead, y + fwd[1] * eye_ahead);
    for (id, p) in [(names.0, cross), (names.1, eye)] {
        let mut def = ActorSpawnDef::new(id, "static_prop", p);
        def.tag = Some("pickup".into());
        s.spawn_actor_from_def(&def);
    }
}

fn label(p: &Option<impl AsRef<str>>) -> String {
    p.as_ref().map(|l| l.as_ref().to_string()).unwrap_or_default()
}

/// A 6 x 3 room; player 0 at (1.5, 0.6) facing north and a guest at (4.5, 2.4) facing south,
/// each with its own crosshair and eye-line pickups.
fn gaze_scene(mode: ViewMode) -> GameSession {
    let mut b = WorldBuilder::new();
    let r = room(&mut b, 6, 3, 2.0);
    let mut s = session(b, Pose::new(r.at(1, 0), 0.5, 0.6, FRAC_PI_2));
    s.interact_by_gaze = true;
    s.add_guest(Pose::new(r.at(4, 2), 0.5, 0.4, -FRAC_PI_2)).expect("a guest");
    gaze_pair(&mut s, &r, 0, (1.5, 0.6, FRAC_PI_2), ("crossaim", "eyeline"));
    gaze_pair(&mut s, &r, 1, (4.5, 2.4, -FRAC_PI_2), ("guestcross", "guesteye"));
    for i in 0..2 {
        assert!(s.set_view_mode(i, mode));
        s.player_mut(i).snap_view();
    }
    s
}

#[test]
fn gaze_and_prompt_follow_the_crosshair() {
    // Third person: the prompt and the press take the pickup under the crosshair.
    let mut s = gaze_scene(ViewMode::ThirdPerson);
    idle_step(&mut s);
    assert!(s.third_person_active(0) && s.third_person_active(1));
    let p0 = s.nearby_prompt.as_ref().map(|p| p.label.clone());
    assert!(label(&p0).contains("crossaim"), "player 0's prompt: {p0:?}");
    let g0 = s.guest_prompts.first().cloned().flatten().map(|p| p.label);
    assert!(label(&g0).contains("guestcross"), "the guest's prompt: {g0:?}");
    let press = PlayerInput { interact: true, ..PlayerInput::default() };
    assert_eq!(interacted(&mut s, [press, idle()]), vec!["crossaim".to_string()], "player 0's press");
    assert!(s.collected_items.contains("crossaim"));
    // The guest's own press, in its turn of the step, aims with its own camera.
    assert_eq!(interacted(&mut s, [idle(), press]), vec!["guestcross".to_string()], "the guest's press");

    // First person: the one on the eye's look line.
    let mut s = gaze_scene(ViewMode::FirstPerson);
    idle_step(&mut s);
    let p0 = s.nearby_prompt.as_ref().map(|p| p.label.clone());
    assert!(label(&p0).contains("eyeline"), "first person, player 0's prompt: {p0:?}");
    let g0 = s.guest_prompts.first().cloned().flatten().map(|p| p.label);
    assert!(label(&g0).contains("guesteye"), "first person, the guest's prompt: {g0:?}");
    assert_eq!(interacted(&mut s, [press, press]), vec!["eyeline".to_string(), "guesteye".to_string()]);
}

/// One step with these inputs; the ids of the actors interacted with, in order.
fn interacted(s: &mut GameSession, inputs: [PlayerInput; 2]) -> Vec<String> {
    let out = s.step_players(&inputs, DT);
    out.events
        .iter()
        .filter_map(|e| match e {
            GameEvent::ActorInteracted { actor_id, .. } => Some(actor_id.clone()),
            _ => None,
        })
        .collect()
}

#[test]
fn first_person_and_override_aim_from_the_eye() {
    let mut b = WorldBuilder::new();
    let r = room(&mut b, 6, 6, 2.0);
    let spawn = Pose::new(r.at(2, 2), 0.5, 0.5, 0.3);
    let mut s = session(b, spawn);
    place(&mut s, 0, spawn, 0.1);
    // Walking: the eye camera bobs and rolls.
    for _ in 0..20 {
        s.step(&PlayerInput { move_forward: 1.0, ..PlayerInput::default() }, DT);
    }
    assert_eq!(s.aim_camera(0), s.player.camera(&s.world), "first person");

    let p = s.player.pose;
    place(&mut s, 0, p, 0.1);
    third_person_now(&mut s, 0);
    assert_ne!(s.aim_camera(0), s.player.camera(&s.world), "third person aims at the crosshair");
    let mut cam = s.player.camera(&s.world);
    cam.pos[2] += 0.5;
    s.set_camera_override(0, Some(cam));
    assert!(!s.third_person_active(0));
    assert_eq!(s.aim_camera(0), s.player.camera(&s.world), "a game camera: the eye");
    // The shot in the step aims from the eye too.
    let eye = s.player.camera(&s.world);
    let (cell, _, dir) = fire(&mut s);
    assert_eq!((cell, dir), (eye.cell, eye.basis().0), "a game camera: the shot leaves along the look");
}

#[test]
fn movement_hud_and_listener_are_unchanged() {
    // Regression guard: the view does not change how a player moves, its HUD or the listener.
    let make = |mode: ViewMode| {
        let mut b = WorldBuilder::new();
        let r = room(&mut b, 8, 8, 2.5);
        let spawn = Pose::new(r.at(3, 3), 0.5, 0.5, 0.2);
        let mut s = session(b, spawn);
        place(&mut s, 0, spawn, 0.0);
        assert!(s.set_view_mode(0, mode));
        s.player.snap_view();
        s
    };
    let mut fp = make(ViewMode::FirstPerson);
    let mut tp = make(ViewMode::ThirdPerson);
    for f in 0..90 {
        let input = PlayerInput {
            move_forward: if f % 30 < 20 { 1.0 } else { -0.5 },
            move_right: if f % 17 < 8 { 0.6 } else { -0.4 },
            look_yaw_delta: 0.03 * ((f % 11) as f32 - 5.0),
            look_pitch_delta: 0.01 * ((f % 9) as f32 - 4.0),
            sprint: (20..45).contains(&f),
            crouch: (50..65).contains(&f),
            jump: f == 70,
            jump_held: (70..74).contains(&f),
            ..PlayerInput::default()
        };
        fp.step(&input, DT);
        tp.step(&input, DT);
        let (a, b) = (&fp.player, &tp.player);
        assert_eq!(a.pose, b.pose, "frame {f}: pose");
        assert_eq!(a.phys.z, b.phys.z, "frame {f}: feet");
        assert_eq!(a.pitch, b.pitch, "frame {f}: pitch");
        assert!((-1.2..=1.1).contains(&a.pitch), "frame {f}: the pitch stays within both limits");
        assert_eq!(fp.listener_pose(), a.pose, "frame {f}: first-person listener");
        assert_eq!(tp.listener_pose(), b.pose, "frame {f}: third-person listener");
        let ui = |s: &GameSession| s.build_ui_context_for_player(0, Vec::new(), UiSettingsSnapshot::default(), None);
        assert!(ui(&fp) == ui(&tp), "frame {f}: HUD");
    }
    assert!(tp.third_person_active(0) && !fp.third_person_active(0));
}

#[test]
fn strafing_follows_the_screen_in_a_mirrored_chart() {
    // Regression guard. Two 3 x 3 rooms: A's `at(0,1)` west edge glued to B's `at(2,1)` east edge
    // through a mirrored seam. Walk west through it.
    let mut b = WorldBuilder::new();
    let a = room(&mut b, 3, 3, 2.0);
    let bp = room(&mut b, 3, 3, 2.0);
    b.link_ex(a.at(0, 1), 2, bp.at(2, 1), 0, EdgeKind::Open, true, 0.0);
    let spawn = Pose::new(a.at(1, 1), 0.5, 0.5, PI);
    let mut s = session(b, spawn);
    place(&mut s, 0, spawn, 0.0);
    for _ in 0..240 {
        if bp.contains(s.player.pose.cell) && s.player.pose.cell == bp.at(1, 1) {
            break;
        }
        s.step(&PlayerInput { move_forward: 1.0, ..PlayerInput::default() }, DT);
    }
    assert_eq!(s.player.pose.cell, bp.at(1, 1), "walked through the seam into B");
    assert!(s.player.pose.mirror, "the player's chart is mirrored");
    let mut pose = s.player.pose;
    pose.x = 0.5;
    pose.y = 0.5;
    place(&mut s, 0, pose, 0.0);
    third_person_now(&mut s, 0);

    for (input, axis) in [
        (PlayerInput { move_right: 1.0, ..PlayerInput::default() }, 1usize),
        (PlayerInput { move_forward: 1.0, ..PlayerInput::default() }, 0usize),
    ] {
        let p = s.player.pose;
        place(&mut s, 0, p, 0.0);
        let fc = s.player.third_person_camera(&s.world).expect("third-person camera");
        let view = s.view_camera(0).basis();
        let want = if axis == 1 { view.1 } else { view.0 };
        s.step(&input, DT);
        assert_eq!(s.player.pose.cell, p.cell, "one step stays in the cell");
        let d = [s.player.pose.x - p.x, s.player.pose.y - p.y, 0.0];
        assert!(d[0].hypot(d[1]) > 1.0e-5, "the player moved: {d:?}");
        let on_screen = dot(fc.xf.dir3(d), want);
        assert!(on_screen > 0.0, "axis {axis}: the move {d:?} goes the screen's way ({on_screen})");
    }
}

#[test]
fn flashlight_is_the_characters_in_third_person() {
    let defaults = manifold_render::FlashlightState::default();
    let spots_near = |s: &GameSession, i: usize| {
        let p = s.player(i);
        let eye = p.eye_pos();
        s.build_dynamic_lights()
            .into_iter()
            .filter(|l| l.spot_cos > 0.0 && l.cell == p.pose.cell && dist(l.pos, eye) <= 0.25)
            .collect::<Vec<_>>()
    };

    let (mut s, c) = corridor_at(2, 0.5, 0.0);
    assert!(s.set_view_mode(0, ViewMode::FirstPerson));
    idle_step(&mut s);
    s.player.flashlight_on = true;
    assert!(s.flashlight_state_for(0).enabled && s.flashlight_state().enabled, "first person: the headlamp");
    assert!(spots_near(&s, 0).is_empty(), "first person: no spot at the character");

    third_person_now(&mut s, 0);
    assert!(!s.flashlight_state_for(0).enabled && !s.flashlight_state().enabled, "third person: no headlamp");
    let spots = spots_near(&s, 0);
    assert_eq!(spots.len(), 1, "third person: one spot at the character: {spots:?}");
    let l = spots[0];
    let f = s.aim_camera(0).basis().0;
    near3(l.spot_dir, f, 1.0e-3, "the spot points along the aim");
    near(dist(l.pos, s.player.eye_pos()), 0.15, 1.0e-3, "0.15 ahead of the eye");
    // A candela spot with the headlamp's colour, cone and reach; a stylised frame draws it at
    // the headlamp's stylised strength (`manifold_render::stylised_dynamic_light`).
    assert_eq!((l.intensity, l.radius, l.spot_cos), (defaults.candela, defaults.range, defaults.spot_cos));
    assert_eq!((l.units, l.stylised_intensity), (manifold_render::LightUnits::Candela, defaults.intensity));
    assert_eq!(l.color, [1.0, 0.94, 0.82]);
    let styl = manifold_render::stylised_dynamic_light(&l);
    assert_eq!((styl.intensity, styl.radius), (defaults.intensity, defaults.range));
    // The headlamp's linear (1.0, 0.94, 0.82) through the dynamic lights' pow(c, 2.2).
    for (k, lin) in [1.0f32, 0.94, 0.82].into_iter().enumerate() {
        near(styl.color[k].powf(2.2), lin, 2.0e-3, "colour");
    }
    s.player.flashlight_on = false;
    assert!(spots_near(&s, 0).is_empty(), "flashlight off: no spot");

    // Two players: player 1 in third person with its flashlight on, player 0 in first person.
    let (mut s, _) = corridor_at(2, 0.5, 0.0);
    assert!(s.set_view_mode(0, ViewMode::FirstPerson));
    s.add_guest(Pose::new(c.at(5, 0), 0.5, 0.5, PI)).expect("a guest");
    third_person_now(&mut s, 1);
    s.player.flashlight_on = true;
    s.player_mut(1).flashlight_on = true;
    assert!(s.flashlight_state_for(0).enabled, "player 0's headlamp is unaffected");
    assert!(!s.flashlight_state_for(1).enabled, "player 1 has no headlamp");
    assert!(spots_near(&s, 0).is_empty(), "no spot at player 0");
    let spots = spots_near(&s, 1);
    assert_eq!(spots.len(), 1, "player 1's spot: {spots:?}");
    near3(spots[0].spot_dir, s.aim_camera(1).basis().0, 1.0e-3, "player 1's spot points along its aim");
}

#[test]
fn degenerate_aim_uses_the_look_direction() {
    let look = |s: &GameSession| s.player.camera(&s.world).basis().0;

    // A static body around the pivot: the centre ray starts inside its box (distance 0).
    let (mut s, c) = corridor_at(3, 0.5, 0.0);
    let fc = s.player.third_person_camera(&s.world).expect("third-person camera");
    let pivot = global(&c, fc.pivot_cell, fc.pivot_pos);
    let pose = Pose::new(fc.pivot_cell, pivot[0].fract(), pivot[1], 0.0);
    s.physics.add_body(RigidBody::static_hitbox(
        0,
        None,
        pose,
        0.0,
        ColliderShape::Cylinder { radius: 0.1, height: 1.4 },
    ));
    let hit = s
        .physics
        .cast_ray(&s.world, fc.pivot_cell, fc.pivot_pos, fc.pivot_dir, THIRD_PERSON_AIM_RANGE, None)
        .expect("a hit");
    assert_eq!(hit.dist, 0.0, "the ray starts inside the body: {hit:?}");
    near3(s.aim_camera(0).basis().0, look(&s), 1.0e-5, "body around the pivot");

    // Facing a wall with the eye 0.19 from its face: the crosshair's point is beside the pivot.
    let face = 1.0 - manifold_core::consts::WALL_T;
    let (s, _) = corridor_at(7, face - 0.19, 0.0);
    let fc = s.player.third_person_camera(&s.world).expect("third-person camera");
    near(dot(fc.pivot_offset, fc.pivot_offset).sqrt(), 0.3f32.hypot(0.2), 1.0e-4, "the pivot is out in full");
    let hit = s.physics.cast_ray(&s.world, fc.pivot_cell, fc.pivot_pos, fc.pivot_dir, THIRD_PERSON_AIM_RANGE, None);
    near(hit.expect("the wall").dist, 0.19, 1.0e-3, "the wall is 0.19 ahead of the pivot");
    near3(s.aim_camera(0).basis().0, look(&s), 1.0e-5, "eye 0.19 from the wall");
    // 0.25 from the face the target is far enough ahead: not degenerate.
    let (s, _) = corridor_at(7, face - 0.25, 0.0);
    let off = angle(s.aim_camera(0).basis().0, look(&s));
    assert!(off > 0.05, "eye 0.25 from the wall: the aim turns toward the crosshair ({off})");

    // Sky: a 3 x 3 room with a sky ceiling at 2.0; looking up at 0.8 the crosshair's ray meets
    // the lid about 0.95 cells ahead (the east wall is 1.44 away). Sky counts as no hit: the aim
    // is within atan(0.36 / 64) of the look.
    for (ceil_mat, sky) in [(mat::SKY, true), (mat::CEIL_TILE, false)] {
        let mut b = WorldBuilder::new();
        let r = b.euclidean_room(3, 3, 0.0, 2.0, mat::CONCRETE, mat::BRICK, ceil_mat, false, 0);
        let spawn = Pose::new(r.at(1, 1), 0.5, 0.5, 0.0);
        let mut s = session(b, spawn);
        place(&mut s, 0, spawn, 0.8);
        third_person_now(&mut s, 0);
        let fc = s.player.third_person_camera(&s.world).expect("third-person camera");
        let h = s
            .physics
            .cast_ray(&s.world, fc.pivot_cell, fc.pivot_pos, fc.pivot_dir, THIRD_PERSON_AIM_RANGE, None)
            .expect("the ceiling");
        assert_eq!(h.surf == Surf::Sky, sky, "{h:?}");
        let off = angle(s.aim_camera(0).basis().0, look(&s));
        if sky {
            assert!(off <= 0.006, "sky: the aim is the look within 0.006 rad ({off})");
        } else {
            assert!(off > 0.05, "a closed ceiling: the aim turns toward the crosshair ({off})");
        }
    }
}
