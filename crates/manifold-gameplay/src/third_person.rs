//! Built-in third-person view, per local player.
//!
//! Each player's view is first person (the default, the eye camera) or third person
//! ([`ViewMode`], set with [`GameSession::set_view_mode`]). In third person the camera is
//! [`manifold_core::follow::follow_camera`] from the player's eye along its look, with the offsets
//! of the player's [`ThirdPersonRig`]: a pivot above the eye and over the right shoulder, the
//! camera behind the pivot. It follows portals, rotated and mirrored charts and height seams, and
//! cell geometry (walls, closed doors, floors, ceilings, sky lids, pillars, props) pulls it in;
//! meshes, sprites and physics bodies do not.
//!
//! - **Shoulder pull-in.** A standard door (0.48 cells wide) is narrower than twice the default
//!   shoulder (0.3): with the full shoulder the camera would rest against the wall beside a door
//!   behind the player. So the view also tries the pivot at 0.75, 0.5, 0.25 and 0 of the
//!   shoulder-and-height offset and takes the largest fraction whose camera stands at least 0.8 of
//!   the farthest one's distance behind the pivot: through a door the camera stays behind the
//!   player (the crosshair a little nearer the body), and once the player is about 1.3 cells past
//!   it the shoulder eases back out. In open rooms, at plain walls and at portals the full
//!   shoulder is kept.
//! - **Smoothing.** The camera's reach (the pivot fraction and the pivot-to-camera distance)
//!   snaps in at once to what the geometry allows and eases back out at
//!   [`ThirdPersonRig::return_rate`]; every placement is clamped again by the geometry of the
//!   frame, so the camera never lags through a wall. Rotation follows the look 1:1. Switching to
//!   third person during play eases the camera out from the head; a player already in third
//!   person when its controller is new (session start, level load, new guest) or after
//!   [`CharacterController::snap_view`] starts fully out.
//! - **Framing in tight spaces.** While the camera stands close behind the pivot (a wall less than
//!   about one cell behind the player: a spawn with its back to a wall, a one-cell corridor), the
//!   pivot comes down, never up, just enough that the bottom of the view reaches the middle of the
//!   body, but never so far that the top of the body sprite's head leaves the view (a mesh
//!   avatar's: see the end of this item): with a wall half a cell
//!   behind (the camera pulled in to 0.36 cells) the head, shoulders and chest show at the left,
//!   the head near the top of the view; with a wall 0.3 cells behind (0.16) only the inner 0.08
//!   cells of the body's 0.4-cell width are in view, at the left edge, since a body 0.3 cells
//!   beside the crosshair cannot fit a view that close: the built-in body sprite's figure is
//!   narrower than its billboard and is then not seen, while a mesh avatar wider than about 0.25
//!   cells shows its inner edge. The crosshair stays 0.1 cells clear of the body (the shoulder
//!   does not move), the camera keeps looking along the look (nothing tilts), the pivot's height
//!   follows the camera's distance (it drops in the frame a wall pulls the camera in and rises as
//!   the camera eases out), and with the default rig and field of view the rig's
//!   [`ThirdPersonRig::height`] is used as set from 1.08 cells back (0.91 at level pitch) and
//!   whenever the player looks down more than about 58 degrees. The rule frames the built-in body
//!   sprite, whose top is 0.08 cells above the eye, whatever the player's avatar: a mesh avatar
//!   about `BODY_H` (0.92 cells) tall reaches 0.10 above the standing eye, where the frame's upper
//!   edge meets the body's centre line when the head rule decides, and its head is nearer the
//!   camera than that line, so with the camera pulled in to under about 0.4 cells (a wall about
//!   half a cell behind) the top of its head can leave the view.
//! - **What the view shows.** The player's own body sprite is seen: in its own third-person view
//!   it is hidden only within [`OWN_BODY_HIDE_DIST`] of the camera, and it is drawn whole where it
//!   reaches over a cell edge (copies go into the neighbour cells it reaches into, since the
//!   renderer tests a sprite only in its own cell). Other sprites, other views and first-person
//!   views are unchanged. First-person view models are not drawn. The look pitch keeps to the
//!   rig's limits, the recoil kick and its recovery included.
//! - **Aiming.** The crosshair means what it shows: shots, throws, doors and exit panels,
//!   [`GameSession::portal_target`], gaze targeting and interaction prompts use
//!   [`GameSession::aim_camera`], the eye turned toward the point the screen centre shows (up to
//!   [`THIRD_PERSON_AIM_RANGE`]; sky counts as that range). Shots still leave the muzzle by the eye
//!   (0.18 ahead, 0.06 below) and fly 0.06 below the eye-to-point line, as in first person, so
//!   cover between the eye and the point stops them: the camera peeking past a corner does not let
//!   the character shoot around it. Movement is camera-relative already (the camera looks along
//!   the player's heading, in mirrored charts too); the listener stays with the character and the
//!   HUD is unchanged.
//! - **Flashlight.** The camera headlamp is off in a third-person view (it would light the
//!   character's back); the player's flashlight is a spot light at the character's eye along the
//!   aim instead ([`GameSession::build_dynamic_lights`]), seen in every view. As a dynamic light it
//!   casts no shadows and reaches the cells within 3 cell steps of the character (about 6 m,
//!   against the headlamp's 12 cells), and takes up to 24 of the frame's 256 GPU dynamic-light
//!   slots.
//! - **Switching.** A player switches its own view with [`crate::PlayerInput::toggle_view`]
//!   (`V` and the right-stick click by default) unless its view is [`PlayerView::locked`]; the
//!   game sets it with [`GameSession::set_view_mode`] either way.
//! - **A player setting.** A checkpoint restore keeps the current view, `LevelManager` level
//!   loads carry every player's view, and a new guest copies player 0's. `replace_world` makes
//!   fresh players; when it is called from `before_step` or `on_tick`, the app gives each player
//!   its previous view back unless the new view differs from the default; set the view in
//!   `on_level_loaded` to override. A replacement outside those hooks, or a new session without a
//!   new `world_generation`, keeps no view.
//! - A game camera ([`GameSession::set_camera_override`]) wins over the built-in view: the view
//!   then shows the game's camera, with view models and the body sprite as in first person, and the
//!   player aims from the eye and has the headlamp, as in first person.

use crate::{CharacterController, GameSession};
use manifold_core::follow::{FollowCamera, FollowOffsets, follow_camera};
use manifold_core::march::Surf;
use manifold_core::topo::xf_of;
use manifold_core::view::{Camera, NO_OWNER, SpriteInst};
use manifold_core::world::{CellId, World};
use manifold_physics::PhysicsWorld;
use serde::{Deserialize, Serialize};

/// In a third-person view the player's own body is not drawn closer than this to the camera
/// (cells; 0.25 = 50 cm, a little more than the body's half-width 0.20). The own body sprite uses
/// it as its `near_skip` (distance along each camera ray).
pub const OWN_BODY_HIDE_DIST: f32 = 0.25;

/// Look pitch limit of first person, and the range the rig's pitch limits are kept in (radians).
const PITCH_LIMIT: f32 = 1.45;

/// Fractions of the shoulder-and-height offset the view tries for the pivot, largest first.
const PIVOT_FRACTIONS: [f32; 5] = [1.0, 0.75, 0.5, 0.25, 0.0];
/// A smaller pivot fraction is used only when the largest one whose camera stands at least this
/// share of the farthest camera's distance behind the pivot is smaller.
const PULL_IN_KEEP: f32 = 0.8;

/// Top of the body above the eye: the body sprite's top is 0.08 above the eye standing
/// (0.90 - 0.82) and crouched (0.50 - 0.42).
const HEAD_TOP: f32 = 0.08;
/// Room the framing keeps between the top of the body and the frame's upper edge.
const HEAD_ROOM: f32 = 0.02;

/// Pivot height above the eye for a camera `boom` behind the pivot, at look pitch `pitch`, with
/// vertical field `fov_y`: `full` (the rig's height times the pivot fraction), lowered (never
/// raised) until the frame's lower edge reaches the middle of the body (halfway between the feet,
/// `eye_height` below the eye, and `HEAD_TOP`), but not below the height that keeps
/// `HEAD_TOP + HEAD_ROOM` inside the frame's upper edge: the head wins when the frame is too
/// short for both.
///
/// For a camera `b` behind a pivot `h` above the eye, looking at pitch `p`, a point `z` above the
/// eye on the vertical through the eye has the view-space slope `(z - h) cos p / (b + (z - h) sin
/// p)`; setting it to `-tan(half)` and `tan(half)` puts the lower edge at `z - h = -b sin(half) /
/// cos(p - half)` and the upper edge at `z - h = b sin(half) / cos(p + half)`. The shoulder does
/// not enter: the view's right is perpendicular to both the look and the vertical.
fn framed_height(full: f32, boom: f32, pitch: f32, fov_y: f32, eye_height: f32) -> f32 {
    let half = 0.5 * fov_y;
    let k = boom * half.sin();
    // How far below / above the pivot the frame's lower / upper edge crosses the vertical through
    // the eye; infinite when that edge never meets it.
    let reach = |c: f32| if c > 1.0e-4 { k / c } else { f32::INFINITY };
    let below = reach((pitch - half).cos());
    let above = reach((pitch + half).cos());
    let middle = 0.5 * (HEAD_TOP - eye_height);
    full.min((middle + below).max(HEAD_TOP + HEAD_ROOM - above))
}

/// How a local player's view is drawn.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ViewMode {
    /// The player's eye ([`CharacterController::camera`]).
    #[default]
    FirstPerson,
    /// The built-in third-person camera ([`CharacterController::third_person_camera`]).
    ThirdPerson,
}

/// The built-in third-person camera of one player (cells and radians). Out-of-range or
/// non-finite values are reported in `GameSession::setup_warnings`, once per player and field (a
/// value that keeps changing is not reported again), and replaced ([`ThirdPersonRig::sanitized`]).
/// A game may change it at run time; the camera eases to it.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ThirdPersonRig {
    /// Behind the pivot (default 1.4 = 2.8 m; 0..=8).
    pub distance: f32,
    /// Pivot above the eye (default 0.2; -1..=2). Lowered, never raised, while the camera stands
    /// close behind the pivot, so the body stays in frame (see the module docs).
    pub height: f32,
    /// Pivot to the right of the eye on screen (default 0.3; -1..=1; negative = left shoulder).
    /// Pulled in, down to 0, where a narrower opening behind the player needs it (see the module
    /// docs).
    pub shoulder: f32,
    /// Lower look pitch limit in third person (default -1.2; within -1.45..=1.45).
    pub pitch_min: f32,
    /// Upper look pitch limit in third person (default 1.1; within -1.45..=1.45).
    pub pitch_max: f32,
    /// How fast the camera moves back out after geometry pushed it in: the fraction of the gap
    /// closed per second on an exponential curve (default 6.0, about 0.4 s to 90 %; `>= 0`);
    /// 0 = at once. It never lags inward.
    pub return_rate: f32,
    /// Vertical field of view (0.05..=3.0 rad); `None` = the first-person one (zoom included).
    pub fov_y: Option<f32>,
}

impl Default for ThirdPersonRig {
    fn default() -> Self {
        Self {
            distance: 1.4,
            height: 0.2,
            shoulder: 0.3,
            pitch_min: -1.2,
            pitch_max: 1.1,
            return_rate: 6.0,
            fov_y: None,
        }
    }
}

const DISTANCE_RANGE: (f32, f32) = (0.0, 8.0);
const HEIGHT_RANGE: (f32, f32) = (-1.0, 2.0);
const SHOULDER_RANGE: (f32, f32) = (-1.0, 1.0);
const PITCH_RANGE: (f32, f32) = (-PITCH_LIMIT, PITCH_LIMIT);
const FOV_RANGE: (f32, f32) = (0.05, 3.0);

/// What is wrong with `v` for a field ranged `lo..=hi`, if anything.
fn range_error(name: &str, v: f32, (lo, hi): (f32, f32)) -> Option<String> {
    if !v.is_finite() {
        Some(format!("{name} is {v}"))
    } else if !(lo..=hi).contains(&v) {
        Some(format!("{name} {v} is outside {lo}..={hi}"))
    } else {
        None
    }
}

/// `Ok` without problems, else `Err` with every `(field, message)` problem's message, in order,
/// joined by `"; "`.
pub(crate) fn join_problems(bad: &[(&'static str, String)]) -> Result<(), String> {
    if bad.is_empty() { Ok(()) } else { Err(bad.iter().map(|(_, m)| m.as_str()).collect::<Vec<_>>().join("; ")) }
}

/// `v` clamped to `lo..=hi`, or `default` when it is not finite.
fn fix(v: f32, default: f32, (lo, hi): (f32, f32)) -> f32 {
    if v.is_finite() { v.clamp(lo, hi) } else { default }
}

impl ThirdPersonRig {
    /// The rig's `distance`, `height` and `shoulder` as `follow_camera` offsets.
    pub fn offsets(&self) -> FollowOffsets {
        FollowOffsets {
            distance: self.distance,
            height: self.height,
            shoulder: self.shoulder,
        }
    }

    /// `Err` naming every field that is not finite or outside its range, and pitch limits out of
    /// order, in one message (`"distance is NaN; pitch_min 2 is outside -1.45..=1.45"`).
    pub fn check(&self) -> Result<(), String> {
        join_problems(&self.problems())
    }

    /// What [`ThirdPersonRig::check`] reports, one `(field, message)` per problem.
    fn problems(&self) -> Vec<(&'static str, String)> {
        let mut bad = Vec::new();
        let range = |name: &'static str, v: f32, r: (f32, f32)| range_error(name, v, r).map(|m| (name, m));
        bad.extend(range("distance", self.distance, DISTANCE_RANGE));
        bad.extend(range("height", self.height, HEIGHT_RANGE));
        bad.extend(range("shoulder", self.shoulder, SHOULDER_RANGE));
        let pitch_min = range("pitch_min", self.pitch_min, PITCH_RANGE);
        let pitch_max = range("pitch_max", self.pitch_max, PITCH_RANGE);
        let pitch_ok = pitch_min.is_none() && pitch_max.is_none();
        bad.extend(pitch_min);
        bad.extend(pitch_max);
        if pitch_ok && self.pitch_min > self.pitch_max {
            bad.push(("pitch order", format!("pitch_min {} is above pitch_max {}", self.pitch_min, self.pitch_max)));
        }
        if !self.return_rate.is_finite() {
            bad.push(("return_rate", format!("return_rate is {}", self.return_rate)));
        } else if self.return_rate < 0.0 {
            bad.push(("return_rate", format!("return_rate {} is below 0", self.return_rate)));
        }
        if let Some(f) = self.fov_y {
            bad.extend(range("fov_y", f, FOV_RANGE));
        }
        bad
    }

    /// Every field finite and in range: a non-finite field takes its default (`fov_y`: `None`),
    /// others are clamped (`return_rate` to `>= 0`); swapped pitch limits are put in order.
    pub fn sanitized(&self) -> Self {
        let d = Self::default();
        let mut pitch_min = fix(self.pitch_min, d.pitch_min, PITCH_RANGE);
        let mut pitch_max = fix(self.pitch_max, d.pitch_max, PITCH_RANGE);
        if pitch_min > pitch_max {
            std::mem::swap(&mut pitch_min, &mut pitch_max);
        }
        Self {
            distance: fix(self.distance, d.distance, DISTANCE_RANGE),
            height: fix(self.height, d.height, HEIGHT_RANGE),
            shoulder: fix(self.shoulder, d.shoulder, SHOULDER_RANGE),
            pitch_min,
            pitch_max,
            return_rate: if self.return_rate.is_finite() { self.return_rate.max(0.0) } else { d.return_rate },
            fov_y: self.fov_y.filter(|f| f.is_finite()).map(|f| f.clamp(FOV_RANGE.0, FOV_RANGE.1)),
        }
    }
}

/// A local player's view settings (see [`CharacterController::view`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PlayerView {
    /// First or third person.
    pub mode: ViewMode,
    /// The third-person camera.
    pub third_person: ThirdPersonRig,
    /// The player's own toggle ([`crate::PlayerInput::toggle_view`]) is ignored (default
    /// `false`); the game still sets the mode with [`GameSession::set_view_mode`]. A
    /// first-person-only game sets it for every player (a new guest copies player 0's view, this
    /// included), and the app's `--third-person` / `--first-person` leave such players alone.
    pub locked: bool,
}

/// Eased third-person reach of one player: the pivot fraction and the pivot-to-camera distance
/// the camera stands at, the mode they were last updated in, and whether the next placement
/// starts fully out (`fresh`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ViewEase {
    mode: ViewMode,
    fresh: bool,
    pivot: f32,
    boom: f32,
}

impl Default for ViewEase {
    fn default() -> Self {
        Self {
            mode: ViewMode::FirstPerson,
            fresh: true,
            pivot: 0.0,
            boom: 0.0,
        }
    }
}

/// `v` eased toward `t`: at once when `t` is nearer, else the share `k` of the gap.
fn ease(v: f32, t: f32, k: f32) -> f32 {
    if t <= v { t } else { v + (t - v) * k }
}

fn norm3(v: [f32; 3]) -> f32 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

impl CharacterController {
    /// The eye: feet plus the current eye height, without head bob, in `pose.cell`'s chart (the
    /// anchor of the third-person camera).
    pub fn eye_pos(&self) -> [f32; 3] {
        [self.pose.x, self.pose.y, self.phys.z + self.eye_z_current]
    }

    /// Look pitch limits of this player's mode: the rig's in third person (sanitized), -1.45..=1.45
    /// in first.
    pub fn pitch_limits(&self) -> (f32, f32) {
        match self.view.mode {
            ViewMode::FirstPerson => PITCH_RANGE,
            ViewMode::ThirdPerson => {
                let rig = self.view.third_person.sanitized();
                (rig.pitch_min, rig.pitch_max)
            }
        }
    }

    /// The third-person camera as this frame places it (eased reach and shoulder, pulled in by the
    /// geometry, the pivot lowered while the camera stands close behind it; see the module docs);
    /// `None` in first person or when the player's cell is outside the world.
    pub fn third_person_camera(&self, world: &World) -> Option<FollowCamera> {
        if self.view.mode != ViewMode::ThirdPerson {
            return None;
        }
        let rig = self.view.third_person.sanitized();
        let e = self.view_ease;
        let (pivot, boom) = if e.fresh {
            self.view_target(world, &rig)?
        } else if e.mode != ViewMode::ThirdPerson {
            (0.0, 0.0)
        } else {
            (e.pivot, e.boom)
        };
        self.follow_framed(world, &rig, pivot, boom)
    }

    /// What this player's view shows when no game camera is in use: [`CharacterController::camera`]
    /// in first person, else [`CharacterController::third_person_camera`]'s camera (the eye when
    /// the player's cell is outside the world).
    pub fn view_camera(&self, world: &World) -> Camera {
        match self.view.mode {
            ViewMode::FirstPerson => self.camera(world),
            ViewMode::ThirdPerson => self.third_person_camera(world).map_or_else(|| self.camera(world), |fc| fc.camera),
        }
    }

    /// Skip the ease-out: from now on until the next step the third-person camera stands as far out
    /// as the geometry and the shoulder pull-in allow, and the next step starts there (after a
    /// teleport, a cut, for a screenshot).
    pub fn snap_view(&mut self) {
        self.view_ease.fresh = true;
    }

    /// Ease the third-person reach toward this frame's target (the session calls it once per step
    /// for every player, after its movement): in at once, out at the rig's `return_rate`. No
    /// random numbers, no allocation.
    pub(crate) fn update_view(&mut self, world: &World, dt: f32) {
        if self.view.mode != ViewMode::ThirdPerson {
            self.view_ease = ViewEase {
                mode: ViewMode::FirstPerson,
                fresh: false,
                pivot: 0.0,
                boom: 0.0,
            };
            return;
        }
        let rig = self.view.third_person.sanitized();
        let Some((pivot_t, boom_t)) = self.view_target(world, &rig) else {
            return;
        };
        let e = &mut self.view_ease;
        if e.fresh {
            e.pivot = pivot_t;
            e.boom = boom_t;
        } else {
            if e.mode != ViewMode::ThirdPerson {
                // Just switched on: out from the head.
                e.pivot = 0.0;
                e.boom = 0.0;
            }
            let k = if rig.return_rate <= 0.0 { 1.0 } else { 1.0 - (-rig.return_rate * dt).exp() };
            e.pivot = ease(e.pivot, pivot_t, k);
            e.boom = ease(e.boom, boom_t, k);
        }
        e.mode = ViewMode::ThirdPerson;
        e.fresh = false;
    }

    /// `follow_camera` from the eye along the look with the rig's offsets, the pivot at fraction
    /// `pivot` of the shoulder-and-height offset and the boom at most `boom`.
    fn follow(&self, world: &World, rig: &ThirdPersonRig, pivot: f32, boom: f32) -> Option<FollowCamera> {
        let offsets = FollowOffsets {
            distance: boom.min(rig.distance),
            height: rig.height * pivot,
            shoulder: rig.shoulder * pivot,
        };
        let fov = rig.fov_y.unwrap_or_else(|| self.eye_fov());
        follow_camera(world, self.pose.cell, self.eye_pos(), self.pose.yaw, self.pitch, self.pose.mirror, offsets, fov)
    }

    /// `follow` with the pivot lowered for the placed boom (`framed_height`): one more placement
    /// only when the camera stands close enough behind the pivot that the height comes down (else
    /// the first placement, unchanged). The second placement is clamped by the geometry like the
    /// first, and the height is not computed again for its boom (no iteration); when it fails, the
    /// first placement is used.
    fn follow_framed(&self, world: &World, rig: &ThirdPersonRig, pivot: f32, boom: f32) -> Option<FollowCamera> {
        let first = self.follow(world, rig, pivot, boom)?;
        let full = rig.height * pivot;
        let fov = rig.fov_y.unwrap_or_else(|| self.eye_fov());
        let h = framed_height(full, first.boom, self.pitch, fov, self.eye_z_current);
        if h >= full {
            return Some(first);
        }
        let offsets = FollowOffsets {
            distance: boom.min(rig.distance),
            height: h,
            shoulder: rig.shoulder * pivot,
        };
        let framed = follow_camera(world, self.pose.cell, self.eye_pos(), self.pose.yaw, self.pitch, self.pose.mirror, offsets, fov);
        Some(framed.unwrap_or(first))
    }

    /// Pivot fraction and boom the camera aims for in this frame's geometry: the pivot as far out
    /// as its own leg reaches, pulled in toward the eye (the shoulder pull-in) while that lets the
    /// camera stand much farther back.
    fn view_target(&self, world: &World, rig: &ThirdPersonRig) -> Option<(f32, f32)> {
        let full = self.follow(world, rig, 1.0, rig.distance)?;
        let req = rig.shoulder.hypot(rig.height);
        let mut a = if req < 1.0e-5 { 1.0 } else { (norm3(full.pivot_offset) / req).min(1.0) };
        // An unblocked pivot leg gives exactly the rig's offsets.
        if a > 1.0 - 1.0e-5 {
            a = 1.0;
        }
        // No boom exceeds the rig's distance, so a full boom this long is kept as it is (the
        // common case: one placement).
        if full.boom >= PULL_IN_KEEP * rig.distance {
            return Some((a, full.boom));
        }
        let mut booms = [full.boom; PIVOT_FRACTIONS.len()];
        for (b, k) in booms.iter_mut().zip(PIVOT_FRACTIONS).skip(1) {
            *b = self.follow(world, rig, a * k, rig.distance).map_or(0.0, |c| c.boom);
        }
        let best = booms.iter().copied().fold(0.0f32, f32::max);
        let i = booms.iter().position(|&b| b >= PULL_IN_KEEP * best).unwrap_or(0);
        Some((a * PIVOT_FRACTIONS[i], booms[i]))
    }
}

/// How far the third-person aim ray looks for the point under the crosshair (cells; 128 m).
pub const THIRD_PERSON_AIM_RANGE: f32 = 64.0;

/// The aim from the eye counts as degenerate (the look direction is used) when the point under
/// the crosshair is less than this cosine from the look: beside or behind the pivot.
const AIM_MIN_COS: f32 = 0.5;

impl CharacterController {
    /// The camera this player aims with: [`CharacterController::camera`] in first person; in third
    /// person the eye ([`CharacterController::eye_pos`], no head bob, roll 0) looking at the point
    /// under the screen centre. That point is where the camera's centre ray, cast from the pivot
    /// with [`PhysicsWorld::cast_ray`] (cell geometry through portals as `march` sees it, plus
    /// every hitbox a shot can hit: NPCs, actor bodies, props, orbs), first hits something within
    /// [`THIRD_PERSON_AIM_RANGE`]; sky (a sky lid or the world's open edge) and nothing in range
    /// count as a point at that range. Ignores game camera overrides: use
    /// [`GameSession::aim_camera`].
    ///
    /// The direction is formed in the eye's chart, unfolded: the eye-to-pivot leg plus the ray's
    /// length along the look, so it holds when the pivot or the point is across a portal or a
    /// mirrored seam. In non-Euclidean worlds the eye's straight line and the crosshair's ray meet
    /// at the point in that unfolded frame; a seam or cone point inside the thin triangle
    /// eye-pivot-point (at most the pivot offset wide, 0.36 cells with the default rig) can make
    /// the eye's line reach another surface. When the point is beside or behind the pivot (a
    /// surface right in front of it, or the pivot inside a body's box) the look direction is used.
    /// No random numbers.
    pub fn aim_camera(&self, world: &World, physics: &PhysicsWorld) -> Camera {
        let Some(fc) = self.third_person_camera(world) else {
            return self.camera(world);
        };
        let (sy, cy) = self.pose.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        let f = [cy * cp, sy * cp, sp];
        let t = match physics.cast_ray(world, fc.pivot_cell, fc.pivot_pos, fc.pivot_dir, THIRD_PERSON_AIM_RANGE, None) {
            Some(h) if h.surf != Surf::Sky => h.dist,
            _ => THIRD_PERSON_AIM_RANGE,
        };
        let o = fc.pivot_offset;
        let a = [o[0] + f[0] * t, o[1] + f[1] * t, o[2] + f[2] * t];
        let len = norm3(a);
        let toward = len >= 1.0e-4 && (a[0] * f[0] + a[1] * f[1] + a[2] * f[2]) >= AIM_MIN_COS * len;
        // A chart's yaw is the angle of the forward vector in either handedness (`mirror` only
        // flips the right vector), so the aim's yaw and pitch come straight from `a`.
        let (yaw, pitch) = if toward {
            (a[1].atan2(a[0]), a[2].atan2(a[0].hypot(a[1])))
        } else {
            (self.pose.yaw, self.pitch)
        };
        Camera {
            cell: self.pose.cell,
            pos: self.eye_pos(),
            yaw,
            pitch,
            roll: 0.0,
            mirror: self.pose.mirror,
            fov_y: self.eye_fov(),
        }
    }
}

impl GameSession {
    /// The camera player `i` aims with (shots, throws, doors and exit panels, `portal_target`,
    /// gaze targeting and prompts): the eye camera ([`CharacterController::camera`]) while a game
    /// camera is in use for view `i` ([`GameSession::camera_override`]: a game with its own camera
    /// aims from the character), else [`CharacterController::aim_camera`] (the eye in first
    /// person, the eye turned toward the crosshair's point in third person). Panics when
    /// `i >= player_count()`, like `view_camera`.
    pub fn aim_camera(&self, i: usize) -> Camera {
        let p = self.player(i);
        if self.camera_override(i).is_some() {
            p.camera(&self.world)
        } else {
            p.aim_camera(&self.world, &self.physics)
        }
    }

    /// [`GameSession::aim_camera`] of the player whose controls are being simulated (inside the
    /// per-player part of the step that player is swapped into `self.player`).
    pub(crate) fn acting_aim_camera(&self) -> Camera {
        if self.camera_override(self.acting_player).is_some() {
            self.player.camera(&self.world)
        } else {
            self.player.aim_camera(&self.world, &self.physics)
        }
    }

    /// Set player `player`'s view mode; `false` (nothing changed) for a player that does not
    /// exist. Works also when the player's view is [`PlayerView::locked`]. Switching to third person during play eases the camera out from the head (call
    /// [`CharacterController::snap_view`] to start fully out). See the module docs.
    pub fn set_view_mode(&mut self, player: usize, mode: ViewMode) -> bool {
        if player >= self.player_count() {
            return false;
        }
        self.player_mut(player).view.mode = mode;
        true
    }

    /// Player `player`'s view mode (`FirstPerson` for a player that does not exist).
    pub fn view_mode(&self, player: usize) -> ViewMode {
        if player < self.player_count() { self.player(player).view.mode } else { ViewMode::FirstPerson }
    }

    /// Whether view `view` shows the built-in third-person camera: the player exists, is in third
    /// person, and no game camera ([`GameSession::camera_override`]) is in use.
    pub fn third_person_active(&self, view: usize) -> bool {
        view < self.player_count()
            && self.player(view).view.mode == ViewMode::ThirdPerson
            && self.camera_override(view).is_none()
    }

    /// Report rigs that fail [`ThirdPersonRig::check`] in `setup_warnings` (once per player and
    /// field: a value that keeps changing is not reported again; the sanitized values are used).
    pub(crate) fn check_view_rigs(&mut self) {
        for i in 0..self.player_count() {
            let bad = self.player(i).view.third_person.problems();
            if !self.first_report(i, "third-person rig", &bad) {
                continue;
            }
            let Err(err) = join_problems(&bad) else { continue };
            let msg = format!("player {i}: third-person rig: {err}; using the corrected values");
            eprintln!("manifold-gameplay: warning: {msg}");
            self.setup_warnings.push(msg);
        }
    }

    /// Whether any field of `bad` (`(field, message)` problems of player `player`'s `setting`) is
    /// reported for the first time; marks them all as reported.
    pub(crate) fn first_report(&mut self, player: usize, setting: &'static str, bad: &[(&'static str, String)]) -> bool {
        let mut first = false;
        for (field, _) in bad {
            first |= self.warned_player_values.insert((player, setting, field));
        }
        first
    }
}

/// Distance of point `p` (in a cell's chart) to edge `e`'s line, inward positive (edges 0 = East,
/// 1 = North, 2 = West, 3 = South).
fn edge_distance(p: [f32; 3], e: usize) -> f32 {
    [1.0 - p[0], 1.0 - p[1], p[0], p[1]][e]
}

/// Push a player's body sprite: in that player's own third-person view (`own_third_person`) with
/// owner `NO_OWNER` and `near_skip` [`OWN_BODY_HIDE_DIST`], followed by its copies
/// ([`push_neighbour_copies`]); otherwise as it is.
pub(crate) fn push_body_sprite(world: &World, out: &mut Vec<SpriteInst>, s: SpriteInst, own_third_person: bool) {
    if !own_third_person {
        out.push(s);
        return;
    }
    let s = SpriteInst {
        owner: NO_OWNER,
        near_skip: OWN_BODY_HIDE_DIST,
        ..s
    };
    out.push(s);
    push_neighbour_copies(world, &s, out);
}

/// Copies of sprite `s` in the neighbour cells its billboard reaches into, so it is drawn whole.
///
/// The renderer tests a sprite only in its own cell (each cell's run of the sorted list, hits
/// before the ray leaves the cell), so the part of a billboard beyond a cell edge is cut away. A
/// copy in the cell across each linked edge within `half_width` of the sprite's centre (and in
/// the corner cell one more such edge away) draws that part: same sprite, centre carried into the
/// neighbour's chart (position with the edge's height shift, yaw), lying outside that cell. A hit
/// needs to lie in the cell being walked, so the copies never draw twice. Only the viewing
/// player's own body gets copies, in its third-person view; other sprites are still cut at cell
/// edges. Each cell gets at most one copy and the sprite's own cell none (at most 4).
pub(crate) fn push_neighbour_copies(world: &World, s: &SpriteInst, out: &mut Vec<SpriteInst>) {
    let n = world.len();
    let hw = s.half_width;
    if (s.cell as usize) >= n || !s.pos.iter().all(|v| v.is_finite()) || !hw.is_finite() || hw <= 0.0 {
        return;
    }
    // Cells that already have a copy: `done[..count]`.
    let mut done: [CellId; 4] = [s.cell; 4];
    let mut count = 0usize;
    let mut take = |c: CellId| {
        if c == s.cell || done[..count].contains(&c) || count >= done.len() {
            return false;
        }
        done[count] = c;
        count += 1;
        true
    };
    // The direct copies and the edge of the copy's cell they came through.
    let mut direct: [Option<(SpriteInst, u8)>; 4] = [None; 4];
    for (e, edge) in world.cell(s.cell).edges.iter().enumerate() {
        let d = edge_distance(s.pos, e);
        if !(0.0..hw).contains(&d) || !edge.linked() || (edge.to as usize) >= n {
            continue;
        }
        if take(edge.to) {
            let x = xf_of(e as u8, edge);
            let copy = SpriteInst {
                cell: edge.to,
                pos: x.point3(s.pos),
                yaw: x.yaw(s.yaw),
                ..*s
            };
            out.push(copy);
            direct[e] = Some((copy, edge.to_edge));
        }
    }
    for (copy, back) in direct.into_iter().flatten() {
        for (e, edge) in world.cell(copy.cell).edges.iter().enumerate() {
            let d = edge_distance(copy.pos, e);
            if e == back as usize || !(0.0..hw).contains(&d) || !edge.linked() || (edge.to as usize) >= n {
                continue;
            }
            if take(edge.to) {
                let x = xf_of(e as u8, edge);
                out.push(SpriteInst {
                    cell: edge.to,
                    pos: x.point3(copy.pos),
                    yaw: x.yaw(copy.yaw),
                    ..copy
                });
            }
        }
    }
}
