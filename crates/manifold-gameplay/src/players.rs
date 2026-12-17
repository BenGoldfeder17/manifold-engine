//! Local multiplayer (`manifold-gameplay::players`): up to [`MAX_PLAYERS`] players in one
//! [`GameSession`].
//!
//! Player 0 is the session's `player` field, as it always was; players `1..` are the `guests`.
//! Every player runs the same character physics, weapons (each its own loadout), void and
//! kill-plane rules, water, jump pads, doors, triggers, interaction and pickups. Hostile NPCs,
//! stalkers and turrets go for the nearest *standing* player; projectiles and explosions hurt
//! every player. A player at 0 HP is *down* ([`GameEvent::PlayerDown`]); the game is over only
//! when every player is down. With no guests nothing here changes what a session does.

use crate::{CharacterController, GameEvent, GameSession, InteractTarget, PlayerInput, ViewVisibility};
use manifold_core::consts::{BODY_H, BODY_H_CROUCH, BODY_R};
use manifold_core::motion::{Body, try_move};
use manifold_core::topo::{Located, Unfolded, Xf, pass_link, pass_sight, unfold, unfold_within, xf_of};
use manifold_core::validate::walk_distances_to;
use manifold_core::view::{Camera, GameStatus, MAX_PLAYERS};
use manifold_core::world::{CellId, NpcBehavior, NpcDisposition, Pose};
use manifold_physics::{PlayerProbe, Projectile};
use manifold_render::FlashlightState;
use manifold_ui::UiInteractPrompt;

use crate::npc::{NpcEntity, ShotSpec, aim_projectile_at_player};

/// Player `i` (0 = `player`, `i` = `guests[i - 1]`). Panics when there is no such player.
pub(crate) fn slot<'a>(
    player: &'a mut CharacterController,
    guests: &'a mut [CharacterController],
    i: usize,
) -> &'a mut CharacterController {
    if i == 0 { player } else { &mut guests[i - 1] }
}

/// Player `i` was caught or lost its last hit point.
///
/// Single player (no guests): exactly the old rule, Game Over and [`GameEvent::PlayerCaught`]
/// (nothing else changes, the health is left as it is). With guests: the player goes down
/// (health 0, [`GameEvent::PlayerDown`]); when nobody is left standing the game is over and
/// [`GameEvent::PlayerCaught`] names `by`. Does nothing unless the game is `Playing`.
///
/// With `death_ends_game` off ([`GameSession::death_ends_game`]) the status is never changed
/// and every session, single player included, takes the second path: the player goes down
/// ([`GameEvent::PlayerDown`]), and [`GameEvent::PlayerCaught`] follows when nobody is left
/// standing. A player that is already down is left alone, so each death is reported once.
pub(crate) fn knock_down(
    player: &mut CharacterController,
    guests: &mut [CharacterController],
    status: &mut GameStatus,
    death_ends_game: bool,
    i: usize,
    by: String,
    events: &mut Vec<GameEvent>,
) {
    if *status != GameStatus::Playing {
        return;
    }
    if guests.is_empty() && death_ends_game {
        *status = GameStatus::GameOver;
        events.push(GameEvent::PlayerCaught { by_actor_id: by });
        return;
    }
    if i > guests.len() {
        return;
    }
    let p = slot(player, guests, i);
    if p.down {
        return;
    }
    p.down = true;
    p.health = 0.0;
    events.push(GameEvent::PlayerDown { player: i });
    if player.down && guests.iter().all(|g| g.down) {
        if death_ends_game {
            *status = GameStatus::GameOver;
        }
        events.push(GameEvent::PlayerCaught { by_actor_id: by });
    }
}

/// The player who caused each of the first `len` events of a step (`spans` from
/// [`GameSession::step_all_player_controls`]; `None` for events the world caused).
pub(crate) fn event_players(spans: &[(usize, std::ops::Range<usize>)], len: usize) -> Vec<Option<usize>> {
    let mut out = vec![None; len];
    for (player, range) in spans {
        for slot in out.get_mut(range.clone()).into_iter().flatten() {
            *slot = Some(*player);
        }
    }
    out
}

/// The local player whose projectile has owner id `owner_id` (`"player"` is 0, `"player:<i>"`
/// is `i`), when that player exists.
pub(crate) fn player_of_owner(owner_id: &str, players: usize) -> Option<usize> {
    let i = if owner_id == "player" { 0 } else { owner_id.strip_prefix("player:")?.parse().ok()? };
    (i < players).then_some(i)
}

/// The built-in HUD status line for one player.
pub(crate) fn status_line(p: &CharacterController) -> String {
    format!(
        "CELL {:03}  HP {:3.0}  AMMO {:02}  LIGHT {}{}",
        p.pose.cell,
        p.health,
        p.ammo,
        if p.flashlight_on { "ON" } else { "OFF" },
        if p.pose.mirror { "  [MIRRORED]" } else { "" }
    )
}

/// A player that NPCs, stalkers and turrets can go for this frame, with the maps they need:
/// walk distances from every cell to the player's cell and the player's sight neighbourhood.
pub(crate) struct ThreatTarget<'a> {
    pub player: usize,
    pub pose: Pose,
    /// Feet height in the player's chart.
    pub z: f32,
    pub noise: f32,
    pub dist: &'a [u32],
    pub sight: &'a [Unfolded],
}

/// Walk distances and sight neighbourhood of each standing guest (`None` when down).
pub(crate) type GuestMaps = Vec<Option<(Vec<u32>, Vec<Unfolded>)>>;

/// Every standing player as a [`ThreatTarget`], in player order. Player 0 uses `maps0` (the
/// maps the step computes anyway). When nobody is standing, player 0 is the only target; if it is
/// down (possible only while the session keeps `Playing` after the last death,
/// [`GameSession::death_ends_game`] off), it comes without maps and without noise, so nothing
/// sees, hears, hunts or shoots at it.
pub(crate) fn threat_targets<'a>(
    player: &CharacterController,
    guests: &[CharacterController],
    noises: &[f32],
    maps0: (&'a [u32], &'a [Unfolded]),
    guest_maps: &'a GuestMaps,
) -> Vec<ThreatTarget<'a>> {
    let noise = |i: usize| noises.get(i).copied().unwrap_or(0.0);
    let first = if player.down {
        ThreatTarget { player: 0, pose: player.pose, z: player.phys.z, noise: 0.0, dist: &[], sight: &[] }
    } else {
        ThreatTarget { player: 0, pose: player.pose, z: player.phys.z, noise: noise(0), dist: maps0.0, sight: maps0.1 }
    };
    let mut out = Vec::with_capacity(1 + guests.len());
    let player0_standing = !player.down;
    for (gi, g) in guests.iter().enumerate() {
        if g.down {
            continue;
        }
        if let Some(Some((dist, sight))) = guest_maps.get(gi) {
            out.push(ThreatTarget { player: gi + 1, pose: g.pose, z: g.phys.z, noise: noise(gi + 1), dist, sight });
        }
    }
    if player0_standing || out.is_empty() {
        out.insert(0, first);
    }
    out
}

/// The target nearest to a threat standing in `cell` at `xy`: shortest walkable path first,
/// then the straight-line distance in the target's sight neighbourhood, then the lowest player
/// index. With one target that target, without looking at anything.
pub(crate) fn nearest_target<'t, 'a>(
    targets: &'t [ThreatTarget<'a>],
    cell: CellId,
    xy: [f32; 2],
) -> &'t ThreatTarget<'a> {
    if targets.len() == 1 {
        return &targets[0];
    }
    let key = |t: &ThreatTarget| {
        let path = t.dist.get(cell as usize).copied().unwrap_or(u32::MAX);
        let straight = t
            .sight
            .iter()
            .find(|u| u.cell == cell)
            .map(|u| {
                let p = u.to_root.point(xy);
                (p[0] - t.pose.x).hypot(p[1] - t.pose.y)
            })
            .unwrap_or(f32::INFINITY);
        (path, straight)
    };
    let mut best = 0;
    let mut best_key = key(&targets[0]);
    for (i, t) in targets.iter().enumerate().skip(1) {
        let k = key(t);
        if k.0 < best_key.0 || (k.0 == best_key.0 && k.1 < best_key.1) {
            best = i;
            best_key = k;
        }
    }
    &targets[best]
}

/// The player an NPC reacts to: the player it is talking to, the player a friendly follower
/// follows (when standing), otherwise the nearest standing player.
pub(crate) fn npc_target<'t, 'a>(
    targets: &'t [ThreatTarget<'a>],
    npc: &NpcEntity,
    is_talking: bool,
    dialogue_player: usize,
) -> &'t ThreatTarget<'a> {
    if targets.len() == 1 {
        return &targets[0];
    }
    let wanted = if is_talking {
        Some(dialogue_player)
    } else if npc.disposition != NpcDisposition::Hostile && npc.behavior == NpcBehavior::FollowPlayer {
        Some(npc.follow_player)
    } else {
        None
    };
    if let Some(p) = wanted
        && let Some(t) = targets.iter().find(|t| t.player == p)
    {
        return t;
    }
    nearest_target(targets, npc.pose.cell, [npc.pose.x, npc.pose.y])
}

/// Every value of a game camera (`pos`, `yaw`, `pitch`, `roll`, `fov_y`) is finite.
fn camera_is_finite(c: &Camera) -> bool {
    c.pos.iter().chain([&c.yaw, &c.pitch, &c.roll, &c.fov_y]).all(|v| v.is_finite())
}

/// Carry the point `p` of `cell`'s chart along the straight line from the cell's centre
/// `[0.5, 0.5]` to it, crossing at each step the edge where the line leaves the current square
/// (on an exact corner, either of the two), until the point is inside a cell's `[0, 1]^2`
/// square. `None` when the line meets an edge that is not linked (a wall) or `p` is not finite.
fn carry_along_line(world: &manifold_core::world::World, cell: CellId, p: [f32; 2]) -> Option<Located> {
    if !p[0].is_finite() || !p[1].is_finite() || (cell as usize) >= world.len() {
        return None;
    }
    let max_steps = ((p[0].abs() + p[1].abs()).ceil() as usize).saturating_add(16).min(4096);
    let mut out = Located { cell, p, xf: Xf::IDENTITY };
    let mut from = [0.5f32, 0.5];
    for _ in 0..max_steps {
        if (0.0..=1.0).contains(&out.p[0]) && (0.0..=1.0).contains(&out.p[1]) {
            return Some(out);
        }
        let d = [out.p[0] - from[0], out.p[1] - from[1]];
        // Parametric distance to each edge the line heads toward (0 = E, 1 = N, 2 = W, 3 = S).
        let heads = [
            (d[0] > 0.0).then(|| (1.0 - from[0]) / d[0]),
            (d[1] > 0.0).then(|| (1.0 - from[1]) / d[1]),
            (d[0] < 0.0).then(|| -from[0] / d[0]),
            (d[1] < 0.0).then(|| -from[1] / d[1]),
        ];
        let (e, t) = heads.iter().enumerate().filter_map(|(e, t)| t.map(|t| (e as u8, t.max(0.0)))).fold(
            None,
            |best: Option<(u8, f32)>, (e, t)| match best {
                Some((_, bt)) if bt <= t => best,
                _ => Some((e, t)),
            },
        )?;
        let edge = &world.cell(out.cell).edges[e as usize];
        if !edge.linked() {
            return None;
        }
        let x = xf_of(e, edge);
        from = x.point([from[0] + d[0] * t, from[1] + d[1] * t]);
        out.p = x.point(out.p);
        out.xf = out.xf.then(&x);
        out.cell = edge.to;
    }
    None
}

/// Most cells [`locate_camera_point`] lists when the straight line is refused.
const CAMERA_FLOOD_CELLS: usize = 4096;

/// The cell holding the point `p` of `cell`'s chart: carried along the straight line from the
/// cell's centre (`carry_along_line`); where that line meets an edge with no cell behind it, the
/// first image (fewest portal steps first, `unfold_within` order) of a cell reachable within
/// `|p - centre| + 1` cells whose square holds `p`. `None` when neither finds one or `p` is not
/// finite. The search lists at most `CAMERA_FLOOD_CELLS` images (fewest portal steps kept), so
/// it stays bounded for a far camera, and a camera written tens of cells from its cell, past
/// that many images, is refused even where a cell holds it.
fn locate_camera_point(world: &manifold_core::world::World, cell: CellId, p: [f32; 2]) -> Option<Located> {
    if let Some(l) = carry_along_line(world, cell, p) {
        return Some(l);
    }
    if !p[0].is_finite() || !p[1].is_finite() {
        return None;
    }
    let reach = camera_reach(p);
    unfold_within(world, cell, [0.5, 0.5], reach, CAMERA_FLOOD_CELLS, pass_link).iter().find_map(|u| {
        let xf = u.to_root.inverse();
        let q = xf.point(p);
        ((0.0..=1.0).contains(&q[0]) && (0.0..=1.0).contains(&q[1])).then_some(Located { cell: u.cell, p: q, xf })
    })
}

/// How far from its cell's centre [`locate_camera_point`] searches for the cell holding `p`.
fn camera_reach(p: [f32; 2]) -> f32 {
    (p[0] - 0.5).hypot(p[1] - 0.5) + 1.0
}

impl GameSession {
    /// Number of local players: 1 + the number of guests.
    pub fn player_count(&self) -> usize {
        1 + self.guests.len()
    }

    /// Player `i` (0 is the `player` field, `i > 0` is `guests[i - 1]`). Panics when
    /// `i >= player_count()`.
    pub fn player(&self, i: usize) -> &CharacterController {
        if i == 0 { &self.player } else { &self.guests[i - 1] }
    }

    /// Player `i`, mutably. Panics when `i >= player_count()`.
    pub fn player_mut(&mut self, i: usize) -> &mut CharacterController {
        slot(&mut self.player, &mut self.guests, i)
    }

    /// Add a local guest standing at `spawn` (feet on the floor there). It gets the default
    /// loadout, full health, player 0's movement tuning (speeds, jump, gravity, air control,
    /// wall-running, maximum health) and player 0's view settings
    /// ([`CharacterController::view`]; a third-person camera starts fully out). Returns the new
    /// player's index; refuses past
    /// [`MAX_PLAYERS`] players and a spawn cell that does not exist.
    pub fn add_guest(&mut self, spawn: Pose) -> Result<usize, String> {
        if self.player_count() >= MAX_PLAYERS {
            return Err(format!("add_guest: a session holds at most {MAX_PLAYERS} local players"));
        }
        if (spawn.cell as usize) >= self.world.len() {
            return Err(format!(
                "add_guest: spawn cell {} does not exist (the world has {} cells)",
                spawn.cell,
                self.world.len()
            ));
        }
        let g = self.new_guest(spawn);
        self.guests.push(g);
        // A camera left at this index (by a game that removed a guest from `guests` directly)
        // is not the new guest's.
        if let Some(stale) = self.camera_overrides.get_mut(self.guests.len()) {
            *stale = None;
        }
        Ok(self.guests.len())
    }

    /// Remove player `i` (a guest; player 0 cannot be removed) and return it. Later guests move
    /// down one index, and so does every player index the session holds: a conversation the
    /// guest owned is closed, its view-model actors
    /// ([`ViewModelMount::player`](crate::ViewModelMount::player)) are removed,
    /// actors and extra meshes shown only in or hidden only from its view become visible in every
    /// view ([`ViewVisibility::All`]), NPCs that followed it follow player 0, its game camera
    /// ([`GameSession::set_camera_override`]) is dropped, and its
    /// [`hud_custom_per_player`](GameSession::hud_custom_per_player) entry and its game prompt
    /// ([`GameSession::set_interact_prompt`]) are removed (later entries move down). If every
    /// remaining player is down while `Playing`, the session transitions to
    /// [`GameStatus::GameOver`] (unless [`GameSession::death_ends_game`] is off: then the status
    /// stays `Playing`).
    pub fn remove_guest(&mut self, i: usize) -> Option<CharacterController> {
        if i == 0 || i > self.guests.len() {
            return None;
        }
        let g = self.guests.remove(i - 1);
        if i - 1 < self.guest_prompts.len() {
            self.guest_prompts.remove(i - 1);
        }
        if i < self.hud_custom_per_player.len() {
            self.hud_custom_per_player.remove(i);
        }
        if i < self.interact_prompt_overrides.len() {
            self.interact_prompt_overrides.remove(i);
        }
        if self.dialogue_player == i {
            self.dismiss_dialogue();
            self.dialogue_player = 0;
        } else if self.dialogue_player > i {
            self.dialogue_player -= 1;
        }
        let mut dropped = Vec::new();
        // The guest's view models go with it, and so does what is attached to them.
        let held: Vec<String> = self
            .actors
            .iter()
            .filter(|a| a.view_model.as_ref().is_some_and(|m| m.player == i))
            .map(|a| a.id.clone())
            .collect();
        self.actors.retain(|a| {
            let gone = a.view_model.as_ref().is_some_and(|m| m.player == i)
                || (a.view_model.is_none() && a.view_model_parent.as_ref().is_some_and(|at| held.contains(&at.parent)));
            if gone {
                dropped.extend(a.body_id);
            }
            !gone
        });
        for bid in dropped {
            self.physics.remove_body(bid);
        }
        let shift = |p: u8| -> Option<u8> {
            match (p as usize).cmp(&i) {
                std::cmp::Ordering::Less => Some(p),
                std::cmp::Ordering::Equal => None,
                std::cmp::Ordering::Greater => Some(p - 1),
            }
        };
        let shift_vis = |v: ViewVisibility| match v {
            ViewVisibility::OnlyIn(p) => shift(p).map_or(ViewVisibility::All, ViewVisibility::OnlyIn),
            ViewVisibility::HiddenIn(p) => shift(p).map_or(ViewVisibility::All, ViewVisibility::HiddenIn),
            ViewVisibility::All => ViewVisibility::All,
        };
        for a in &mut self.actors {
            if let Some(m) = a.view_model.as_mut()
                && m.player > i
            {
                m.player -= 1;
            }
            a.view_visibility = shift_vis(a.view_visibility);
        }
        for m in &mut self.extra_meshes {
            m.view_visibility = shift_vis(m.view_visibility);
        }
        for npc in &mut self.npcs {
            if npc.follow_player == i {
                npc.follow_player = 0;
            } else if npc.follow_player > i {
                npc.follow_player -= 1;
            }
        }
        if i < self.camera_overrides.len() {
            self.camera_overrides.remove(i);
        }
        let shift_idx = |p: usize| match p.cmp(&i) {
            std::cmp::Ordering::Less => Some(p),
            std::cmp::Ordering::Equal => None,
            std::cmp::Ordering::Greater => Some(p - 1),
        };
        self.warned_camera_overrides =
            self.warned_camera_overrides.iter().filter_map(|&(p, r)| shift_idx(p).map(|p| (p, r))).collect();
        self.warned_player_values =
            self.warned_player_values.iter().filter_map(|&(p, s, f)| shift_idx(p).map(|p| (p, s, f))).collect();
        if self.status == GameStatus::Playing && self.player.down && self.guests.iter().all(|g| g.down) {
            if self.death_ends_game {
                self.status = GameStatus::GameOver;
                self.hud.status = GameStatus::GameOver;
                self.post.snow = 0.85;
            }
            self.close_dialogue_of_down_owner();
            self.note_audio_events(&[GameEvent::PlayerCaught { by_actor_id: "environment".into() }]);
        }
        Some(g)
    }

    /// A spawn pose for player `i` next to player 0: a third of a cell to player 0's right
    /// (player 1), left (player 2) or behind (player 3), moved like a body so it never ends
    /// inside a wall, and carried through a portal (with its yaw and mirror state) if it
    /// crosses one.
    pub fn default_guest_spawn(&self, i: usize) -> Pose {
        let base = self.player.pose;
        if (base.cell as usize) >= self.world.len() {
            return base;
        }
        let (sy, cy) = base.yaw.sin_cos();
        let side = if base.mirror { -1.0 } else { 1.0 };
        let right = [sy * side, -cy * side];
        let d = 0.35;
        let delta = match i {
            1 => [right[0] * d, right[1] * d],
            2 => [-right[0] * d, -right[1] * d],
            _ => [-cy * d, -sy * d],
        };
        let mv = try_move(&self.world, base.cell, [base.x, base.y], delta, Body { radius: BODY_R, height: BODY_H });
        let mut pose = Pose::new(mv.cell, mv.p[0], mv.p[1], mv.xf.yaw(base.yaw));
        pose.mirror = base.mirror ^ mv.xf.mirror;
        pose
    }

    /// Camera of player `i`'s view (split-screen): the game's camera set with
    /// [`GameSession::set_camera_override`] while its cell is in the world, else the player's
    /// own view ([`CharacterController::view_camera`]: the eye, or the built-in third-person
    /// camera in [`ViewMode::ThirdPerson`](crate::ViewMode)). Panics when `i >= player_count()`.
    pub fn view_camera(&self, i: usize) -> Camera {
        match self.camera_override(i) {
            Some(cam) => cam,
            None => self.player(i).view_camera(&self.world),
        }
    }

    /// Use `camera` for player `view`'s view (`None`: back to the player's eye). The camera is
    /// in the chart of `camera.cell` (cell-local position; in a mirrored chart its `mirror` must
    /// match), and its own `fov_y` is used, clamped to 0.05..3.0 rad. A position outside the
    /// cell's `[0, 1]^2` square (a chase camera written as the kart's position minus three cells
    /// of its heading, in the kart's cell) is placed in the cell that holds it: carried along the
    /// straight line from the cell's centre through the edges that line crosses into another
    /// cell (closed doors included), or, where that line meets an edge with no cell behind it
    /// (an outer wall, a pillar or a missing cell), in the first cell (fewest portal steps first)
    /// reachable within the point's distance from the centre plus one cell whose square holds
    /// it. Its height, yaw and mirror state are carried as a body crossing those edges would be;
    /// `view_camera` returns the placed camera. This is placement, not occlusion: a camera
    /// behind a wall or a closed door is placed where it is.
    ///
    /// A camera with a non-finite value (any of `pos`, `yaw`, `pitch`, `roll`, `fov_y`), a cell
    /// outside the world, a position no cell reachable that way holds, or a
    /// `view` at or above [`GameSession::player_count`] is ignored and the view keeps the camera
    /// it had. Each kind of refusal is reported once per view in `setup_warnings` (this is a
    /// per-frame call). Aiming, interaction, the compass and the minimap stay with the player;
    /// positional sound is heard from view 0's camera ([`GameSession::listener_pose`]).
    pub fn set_camera_override(&mut self, view: usize, camera: Option<Camera>) {
        if view >= self.player_count() {
            let msg =
                format!("set_camera_override: view {view} ignored: the session has {} player(s)", self.player_count());
            self.warn_camera_override(view, "no such view", msg);
            return;
        }
        let camera = match camera {
            None => None,
            Some(c) => {
                if !camera_is_finite(&c) {
                    let msg =
                        format!("set_camera_override: view {view}: camera with a non-finite value ignored: {c:?}");
                    self.warn_camera_override(view, "non-finite", msg);
                    return;
                }
                if (c.cell as usize) >= self.world.len() {
                    let msg = format!(
                        "set_camera_override: view {view}: camera in cell {} ignored: the world has {} cells",
                        c.cell,
                        self.world.len()
                    );
                    self.warn_camera_override(view, "no such cell", msg);
                    return;
                }
                let inside = (0.0..=1.0).contains(&c.pos[0]) && (0.0..=1.0).contains(&c.pos[1]);
                let c = if inside {
                    c
                } else {
                    match locate_camera_point(&self.world, c.cell, [c.pos[0], c.pos[1]]) {
                        Some(l) => Camera {
                            cell: l.cell,
                            pos: [l.p[0], l.p[1], c.pos[2] + l.xf.dz],
                            yaw: l.xf.yaw(c.yaw),
                            mirror: c.mirror ^ l.xf.mirror,
                            ..c
                        },
                        None => {
                            let msg = format!(
                                "set_camera_override: view {view}: camera at {:?} in cell {} ignored: no cell within {:.1} \
                                 cells of the cell's centre holds that point (it is past an outer wall or a pillar, or the \
                                 cell holding it is farther by portal steps: give the cell the camera is in)",
                                c.pos,
                                c.cell,
                                camera_reach([c.pos[0], c.pos[1]])
                            );
                            self.warn_camera_override(view, "beyond a wall", msg);
                            return;
                        }
                    }
                };
                Some(Camera { fov_y: c.fov_y.clamp(0.05, 3.0), ..c })
            }
        };
        if self.camera_overrides.len() <= view {
            if camera.is_none() {
                return;
            }
            self.camera_overrides.resize(view + 1, None);
        }
        self.camera_overrides[view] = camera;
    }

    /// Push `msg` to `setup_warnings` unless a refusal of this `reason` was already reported
    /// for `view`.
    fn warn_camera_override(&mut self, view: usize, reason: &'static str, msg: String) {
        if self.warned_camera_overrides.insert((view, reason)) {
            self.setup_warnings.push(msg);
        }
    }

    /// The game camera of player `view`'s view, when one is set, its values are finite and its
    /// cell is still in the world (the world can be replaced under it, and `camera_overrides`
    /// can be written directly); `None` when the view shows the player's eye or there is no
    /// player `view`.
    pub fn camera_override(&self, view: usize) -> Option<Camera> {
        if view >= self.player_count() {
            return None;
        }
        self.camera_overrides
            .get(view)
            .copied()
            .flatten()
            .filter(|c| (c.cell as usize) < self.world.len() && camera_is_finite(c))
    }

    /// Where positional sounds are heard from: view 0's game camera (cell, x, y, yaw, mirror)
    /// when set, else player 0's pose.
    pub fn listener_pose(&self) -> Pose {
        match self.camera_override(0) {
            Some(c) => Pose { cell: c.cell, x: c.pos[0], y: c.pos[1], yaw: c.yaw, mirror: c.mirror },
            None => self.player.pose,
        }
    }

    /// The camera headlamp of player `i`'s view: on with the player's flashlight, except in a
    /// built-in third-person view ([`GameSession::third_person_active`]), where the flashlight is
    /// a spot light at the character instead ([`GameSession::build_dynamic_lights`]), and with
    /// [`crate::FlashlightMode::Handheld`], where it is a spot light held away from the eye.
    /// Colour, cone, reach and strength are [`GameSession::flashlight`]'s.
    pub fn flashlight_state_for(&self, i: usize) -> FlashlightState {
        FlashlightState {
            enabled: self.player(i).flashlight_on
                && !self.third_person_active(i)
                && self.flashlight_mode == crate::FlashlightMode::Headlamp,
            ..self.flashlight
        }
    }

    /// Whether player `i` is down (see [`GameEvent::PlayerDown`]). `false` for a player that
    /// does not exist.
    pub fn is_player_down(&self, i: usize) -> bool {
        i < self.player_count() && self.player(i).down
    }

    /// Close the open conversation when the player who owns it is down: a down player gets no
    /// input, so nobody could advance or close it. Called at the end of every step.
    pub(crate) fn close_dialogue_of_down_owner(&mut self) {
        if self.has_open_dialogue() && self.is_player_down(self.dialogue_player) {
            self.dismiss_dialogue();
            self.dialogue_player = 0;
        }
    }

    /// Stand a downed player up again with `health` (at least 1, at most its maximum).
    /// Returns `false` when the player is not down or does not exist. With
    /// [`GameSession::death_ends_game`] off this is the game's respawn call (move the player
    /// first by writing its `pose` and `phys.z`).
    pub fn revive_player(&mut self, i: usize, health: f32) -> bool {
        if !self.is_player_down(i) {
            return false;
        }
        let p = self.player_mut(i);
        p.down = false;
        p.health = health.clamp(1.0, p.max_health.max(1.0));
        true
    }

    /// [`GameSession::aim_at_player`] for player `i`: a projectile from `shooter` at that
    /// player's chest, `None` without a clear line of sight or for a player that does not exist.
    pub fn aim_at_player_index(&self, i: usize, shooter: Pose, muzzle_z: f32, spec: &ShotSpec) -> Option<Projectile> {
        if i >= self.player_count() {
            return None;
        }
        let target = self.player(i);
        if (target.pose.cell as usize) >= self.world.len() {
            return None;
        }
        let sight = unfold(&self.world, target.pose.cell, self.sight_depth, self.sight_max_cells.max(1), pass_sight);
        aim_projectile_at_player(&self.world, &sight, shooter, muzzle_z, target.pose, target.phys.z + 0.65, spec)
    }

    /// Owner id of the projectiles of the player whose controls are being simulated:
    /// `"player"` for player 0, `"player:<i>"` for guest `i`.
    pub(crate) fn acting_owner_id(&self) -> String {
        if self.acting_player == 0 { "player".into() } else { format!("player:{}", self.acting_player) }
    }

    /// Run every player's controls in player order. A guest is swapped into the `player` field
    /// for its turn, so it goes through exactly the code player 0 does. Returns each player's
    /// noise and the range of `events` each player produced.
    #[allow(clippy::type_complexity)]
    pub(crate) fn step_all_player_controls(
        &mut self,
        inputs: &[PlayerInput],
        dt: f32,
        events: &mut Vec<GameEvent>,
        raw_sounds: &mut Vec<manifold_core::view::SoundAt>,
        dirty_cells: &mut Vec<CellId>,
    ) -> (Vec<f32>, Vec<(usize, std::ops::Range<usize>)>) {
        let n = self.player_count();
        let mut noises = Vec::with_capacity(n);
        let mut spans = Vec::with_capacity(n);
        for i in 0..n {
            let input =
                if self.player(i).down { PlayerInput::default() } else { inputs.get(i).copied().unwrap_or_default() };
            let start = events.len();
            let noise = if i == 0 {
                self.step_player_controls(&input, dt, events, raw_sounds, dirty_cells)
            } else {
                std::mem::swap(&mut self.player, &mut self.guests[i - 1]);
                self.acting_player = i;
                self.swap_turn_timers();
                let noise = self.step_player_controls(&input, dt, events, raw_sounds, dirty_cells);
                self.swap_turn_timers();
                self.acting_player = 0;
                std::mem::swap(&mut self.player, &mut self.guests[i - 1]);
                noise
            };
            noises.push(noise);
            spans.push((i, start..events.len()));
        }
        (noises, spans)
    }

    /// Swap the per-player timers the controls step keeps outside the controller (the throw
    /// cooldown in the session, each jump pad's `player_cooldown` in the physics world) with the
    /// ones stored in the controller in the `player` field. Called around a guest's turn, so
    /// every player has its own cooldowns, each counted down once per frame in its own turn;
    /// player 0's stay where they always were.
    fn swap_turn_timers(&mut self) {
        std::mem::swap(&mut self.throw_cooldown, &mut self.player.throw_cooldown);
        let pads = &mut self.player.pad_cooldowns;
        pads.resize(self.physics.fields.len(), 0.0);
        for (field, own) in self.physics.fields.iter_mut().zip(pads.iter_mut()) {
            std::mem::swap(&mut field.player_cooldown, own);
        }
    }

    /// Every player's body for the physics step.
    pub(crate) fn player_probes(&self) -> Vec<PlayerProbe> {
        (0..self.player_count())
            .map(|i| {
                let p = self.player(i);
                PlayerProbe {
                    pose: p.pose,
                    z: p.phys.z,
                    vel: p.phys.vel,
                    radius: BODY_R,
                    height: if p.crouched { BODY_H_CROUCH } else { BODY_H },
                    targetable: !p.down,
                }
            })
            .collect()
    }

    /// Walk distances and sight neighbourhood of every standing guest (empty without guests).
    pub(crate) fn guest_threat_maps(&self) -> GuestMaps {
        self.guests
            .iter()
            .map(|g| {
                if g.down || (g.pose.cell as usize) >= self.world.len() {
                    return None;
                }
                let dist = walk_distances_to(&self.world, &[g.pose.cell]);
                let sight = unfold(&self.world, g.pose.cell, self.sight_depth, self.sight_max_cells.max(1), pass_sight);
                Some((dist, sight))
            })
            .collect()
    }

    /// The interaction prompt for a player standing at `pose` (feet at `feet_z`, eye `eye_z`
    /// above them, looking along `view_dir`) with sight neighbourhood `sight`: what
    /// [`GameSession::interact_target`] picks, with friendly NPCs offered up to 0.35 beyond
    /// their interact radius; interactable actors need their `interact_radius` and a clear line
    /// from the eye.
    pub(crate) fn interact_prompt_for(
        &self,
        pose: Pose,
        feet_z: f32,
        eye_z: f32,
        view_dir: [f32; 3],
        sight: &[Unfolded],
    ) -> Option<UiInteractPrompt> {
        match self.interact_target(pose, feet_z, eye_z, view_dir, sight, Some(0.35))? {
            InteractTarget::Npc(ni) => {
                let npc = &self.npcs[ni];
                Some(UiInteractPrompt {
                    key_hint: "E".into(),
                    label: format!("Talk to {}", npc.name),
                    subtitle: if npc.title.is_empty() {
                        npc.role_display().into()
                    } else {
                        format!("{} · {}", npc.title, npc.faction)
                    },
                    accent: npc.portrait_color,
                })
            }
            InteractTarget::Actor(ai) => {
                let actor = &self.actors[ai];
                let verb = if actor.tag.as_deref() == Some("pickup") { "Collect" } else { "Interact with" };
                let label = match (&actor.interact_prompt, &actor.display_name) {
                    (Some(text), _) => text.clone(),
                    (None, Some(name)) => format!("{verb} {name}"),
                    (None, None) => format!("{verb} {}", actor.id.replace('_', " ")),
                };
                Some(UiInteractPrompt {
                    key_hint: "E".into(),
                    label,
                    subtitle: actor.tag.clone().unwrap_or_default().to_ascii_uppercase(),
                    accent: UiInteractPrompt::DEFAULT_ACCENT,
                })
            }
        }
    }

    /// Show the game's own interaction prompt in player `player`'s HUD (`Some`), or go back to
    /// the engine's prompt (`None`). For things the engine does not know as interactable actors
    /// or NPCs (resources drawn with `extra_meshes`, a game's own doors): the game runs its own
    /// reach or gaze test, sets the prompt while a target is in reach and clears it when none is.
    /// While set it replaces the engine's prompt for that player and it stays until cleared (the
    /// step does not touch it); `nearby_prompt` / `guest_prompts` still hold the engine's own
    /// result. Setting the same prompt every frame costs nothing extra; the HUD redraws only when
    /// the prompt changes. The HUD switch `hud.panels.interact_prompt` hides it like the engine's.
    /// The interact key is not routed: read `PlayerInput::interact` / `interact_held` in
    /// `before_step`. Returns `false` (and changes nothing) for a player that does not exist.
    pub fn set_interact_prompt(&mut self, player: usize, prompt: Option<UiInteractPrompt>) -> bool {
        if player >= self.player_count() {
            return false;
        }
        if self.interact_prompt_overrides.len() <= player {
            if prompt.is_none() {
                return true;
            }
            self.interact_prompt_overrides.resize(player + 1, None);
        }
        self.interact_prompt_overrides[player] = prompt;
        true
    }

    /// The interaction prompt player `player`'s HUD shows: the game's
    /// ([`GameSession::set_interact_prompt`]) when set, else the engine's (`nearby_prompt` for
    /// player 0, `guest_prompts[player - 1]` for a guest). `None` when there is neither, or no
    /// such player.
    pub fn interact_prompt(&self, player: usize) -> Option<&UiInteractPrompt> {
        if player >= self.player_count() {
            return None;
        }
        if let Some(Some(own)) = self.interact_prompt_overrides.get(player) {
            return Some(own);
        }
        if player == 0 { self.nearby_prompt.as_ref() } else { self.guest_prompts.get(player - 1)?.as_ref() }
    }

    /// The guests' share of an explosion (player 0's is in `trigger_explosion_owned`): the same
    /// impulse and `player_damage * falloff` for every standing guest in range.
    pub(crate) fn blast_guests(
        &mut self,
        cell: CellId,
        pos: [f32; 3],
        radius: f32,
        force: f32,
        player_damage: f32,
        events: &mut Vec<GameEvent>,
    ) {
        for gi in 0..self.guests.len() {
            let g = &self.guests[gi];
            if g.down {
                continue;
            }
            let Some(h) = self.physics.player_explosion_hit(&self.world, cell, pos, radius, force, g.pose, g.phys.z)
            else {
                continue;
            };
            let g = &mut self.guests[gi];
            g.phys.vel[0] += h.impulse[0] * 0.22;
            g.phys.vel[1] += h.impulse[1] * 0.22;
            g.phys.vel[2] += h.impulse[2] * 0.22;
            if h.impulse[2] > 0.2 {
                g.phys.grounded = false;
            }
            let dmg = player_damage.max(0.0) * h.falloff;
            // During a guest's own turn its slot holds player 0 (the guest is in `player`).
            let who = if gi + 1 == self.acting_player { 0 } else { gi + 1 };
            self.hurt_player(who, dmg, "explosion", Some((cell, [pos[0], pos[1]])), events);
        }
    }

    /// Put back the guests of a restored state, keeping the current number of guests (see
    /// [`GameSession::restore_state`]).
    pub(crate) fn restore_guests(&mut self, saved: Vec<CharacterController>) {
        let live = self.guests.len();
        self.guests = saved;
        self.guests.truncate(live);
        while self.guests.len() < live {
            let pose = self.default_guest_spawn(self.guests.len() + 1);
            let g = self.new_guest(pose);
            self.guests.push(g);
        }
        self.guest_prompts.clear();
        self.dialogue_player = 0;
    }

    /// After a checkpoint restore every player stands: not down, and with its saved health when
    /// that was positive, otherwise full health. A snapshot taken while someone was down (or at
    /// 0 HP in a single-player session) would otherwise bring the death back with it.
    pub(crate) fn stand_all_players(&mut self) {
        for i in 0..self.player_count() {
            let p = self.player_mut(i);
            p.down = false;
            if p.health <= 0.0 || !p.health.is_finite() {
                p.health = p.max_health.max(1.0);
            }
        }
    }

    /// A fresh guest at `spawn` with player 0's movement tuning.
    fn new_guest(&self, spawn: Pose) -> CharacterController {
        let p0 = &self.player;
        let mut g = CharacterController::new(spawn);
        g.walk_speed = p0.walk_speed;
        g.sprint_speed = p0.sprint_speed;
        g.crouch_speed = p0.crouch_speed;
        g.comfort_bob_scale = p0.comfort_bob_scale;
        g.max_health = p0.max_health;
        g.health = p0.max_health;
        g.battery_drain = p0.battery_drain;
        g.battery_drains = p0.battery_drains;
        g.phys.gravity = p0.phys.gravity;
        g.phys.jump_speed = p0.phys.jump_speed;
        g.phys.air_control = p0.phys.air_control;
        g.phys.wall_run_enabled = p0.phys.wall_run_enabled;
        g.phys.wall_run_min_speed = p0.phys.wall_run_min_speed;
        g.phys.wall_run_gravity_scale = p0.phys.wall_run_gravity_scale;
        g.phys.wall_run_max_time = p0.phys.wall_run_max_time;
        g.view = p0.view;
        g.avatar = p0.avatar.clone();
        if (spawn.cell as usize) < self.world.len() {
            g.phys.z = self.world.cell(spawn.cell).floor.at(spawn.x, spawn.y);
        }
        g
    }

    /// The HUD status line of player `i` (the session's `status_line_override` when set).
    pub(crate) fn status_line_for(&self, i: usize) -> String {
        if i == 0 {
            return self.hud.status_line.clone();
        }
        match &self.status_line_override {
            Some(line) => line.clone(),
            None => status_line(self.player(i)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use manifold_assets::AssetRegistry;
    use manifold_core::builder::WorldBuilder;
    use manifold_core::consts::mat;
    use manifold_core::view::PostProfile;
    use manifold_core::world::LevelMeta;

    fn test_session() -> GameSession {
        let mut b = WorldBuilder::new();
        let room = b.euclidean_room(3, 3, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
        let world = b.finish(LevelMeta { spawn: Pose::new(room.at(1, 1), 0.5, 0.5, 0.0), ..LevelMeta::default() });
        GameSession::new(world, AssetRegistry::empty(), PostProfile::CleanModern)
    }

    #[test]
    fn removing_last_standing_guest_while_player_zero_is_down_triggers_game_over() {
        let mut session = test_session();
        let g1_spawn = session.default_guest_spawn(1);
        let g2_spawn = session.default_guest_spawn(2);
        assert_eq!(session.add_guest(g1_spawn).expect("add guest 1"), 1);
        assert_eq!(session.add_guest(g2_spawn).expect("add guest 2"), 2);

        // Player 0 loses all health -> goes down while standing guests keep the session Playing.
        session.player.health = 0.0;
        let inputs = [PlayerInput::default(); 3];
        let out = session.step_players(&inputs, 1.0 / 60.0);
        assert!(out.events.contains(&GameEvent::PlayerDown { player: 0 }));
        assert!(session.player.down);
        assert_eq!(session.status, GameStatus::Playing);

        // Removing one guest leaves another standing guest -> still Playing.
        assert!(session.remove_guest(1).is_some());
        assert_eq!(session.status, GameStatus::Playing);

        // Removing the last standing guest leaves nobody standing -> GameOver (no softlock).
        assert!(session.remove_guest(1).is_some());
        assert_eq!(session.status, GameStatus::GameOver);
        assert_eq!(session.hud.status, GameStatus::GameOver);
        assert!((session.post.snow - 0.85).abs() < 1e-6);
    }
}
