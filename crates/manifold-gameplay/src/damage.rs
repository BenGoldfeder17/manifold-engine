//! Hurting players (`manifold-gameplay::damage`): one damage path for the engine's own sources
//! (NPC melee, projectiles, explosions, falls, the `damage_player` rule action) and for games
//! ([`GameSession::damage_player`], [`GameSession::damage_player_from`],
//! [`GameSession::kill_player`]).
//!
//! Every hit that takes health emits [`GameEvent::PlayerDamaged`] (sound-event name
//! `player_damaged`) and starts the struck player's hurt feedback: a flash that fades over
//! [`HURT_FLASH_SECS`] ([`CharacterController::hurt_flash`]) and the place the damage came from
//! ([`CharacterController::hurt_source`], [`GameSession::hurt_direction`]), which the built-in
//! HUD draws as a red arc round the screen centre while [`GameSession::hurt_feedback`] is on.

use crate::{CharacterController, GameEvent, GameSession, players};
use manifold_core::topo::{pass_sight, unfold};
use manifold_core::view::GameStatus;
use manifold_core::world::CellId;
use std::f32::consts::{PI, TAU};

/// Seconds the hurt flash of a player lasts after a hit ([`CharacterController::hurt_flash`]).
pub const HURT_FLASH_SECS: f32 = 0.45;

/// Take `amount` health from `p` (player `player`), start its hurt feedback and report
/// [`GameEvent::PlayerDamaged`]. Returns the health removed: 0 (and nothing happens) for an
/// amount that is NaN or not positive, a down player, or a player without health left. An
/// infinite amount takes all the health, as the engine's own sources always did (the public
/// calls refuse it before getting here). Death is the caller's business.
pub(crate) fn apply_hurt(
    p: &mut CharacterController,
    player: usize,
    amount: f32,
    source: &str,
    from: Option<(CellId, [f32; 2])>,
    events: &mut Vec<GameEvent>,
) -> f32 {
    if amount.is_nan() || amount <= 0.0 || p.down || p.health.is_nan() || p.health <= 0.0 {
        return 0.0;
    }
    let removed = amount.min(p.health);
    p.health = (p.health - amount).max(0.0);
    p.hurt_timer = HURT_FLASH_SECS;
    p.hurt_from = from;
    events.push(GameEvent::PlayerDamaged {
        player,
        amount: removed,
        health: p.health,
        source: source.to_string(),
        from,
    });
    removed
}

impl CharacterController {
    /// Strength of this player's hurt flash: 1 right after a hit that took health, falling
    /// linearly to 0 over [`HURT_FLASH_SECS`] of simulated time. For a game's own hurt effect
    /// (a vignette, a camera kick); the built-in HUD indicator uses the same value.
    pub fn hurt_flash(&self) -> f32 {
        (self.hurt_timer / HURT_FLASH_SECS).clamp(0.0, 1.0)
    }

    /// Where the last hit came from, while its flash lasts: a cell and a position in that cell's
    /// chart (an NPC's or shooter's position, a blast's centre, the point a game passed to
    /// [`GameSession::damage_player_from`]). `None` after the flash, and for damage without a
    /// place (a fall, a rule, [`GameSession::damage_player`]).
    pub fn hurt_source(&self) -> Option<(CellId, [f32; 2])> {
        self.hurt_from.filter(|_| self.hurt_timer > 0.0)
    }

    /// Count the hurt flash down by `dt` seconds.
    pub(crate) fn tick_hurt(&mut self, dt: f32) {
        self.hurt_timer = (self.hurt_timer - dt).max(0.0);
        if self.hurt_timer <= 0.0 {
            self.hurt_from = None;
        }
    }
}

impl GameSession {
    /// Player `player`'s controller while the step may have a guest swapped into the `player`
    /// field for its turn (`acting_player`): the acting player is in the `player` field and
    /// player 0 in the acting guest's slot. Outside a guest's turn this is
    /// [`GameSession::player_mut`]. Panics when `player >= player_count()`.
    fn turn_slot_mut(&mut self, player: usize) -> &mut CharacterController {
        let acting = self.acting_player;
        if player == acting {
            &mut self.player
        } else if player == 0 {
            &mut self.guests[acting - 1]
        } else {
            &mut self.guests[player - 1]
        }
    }

    /// The engine's damage path: [`apply_hurt`] on player `player` (0 for a player that does not
    /// exist), also while a guest's controls run. Death is handled by the caller or by the
    /// end-of-step sweep.
    pub(crate) fn hurt_player(
        &mut self,
        player: usize,
        amount: f32,
        source: &str,
        from: Option<(CellId, [f32; 2])>,
        events: &mut Vec<GameEvent>,
    ) -> f32 {
        if player >= self.player_count() {
            return 0.0;
        }
        apply_hurt(self.turn_slot_mut(player), player, amount, source, from, events)
    }

    /// Hurt player `player` by `amount` health points on behalf of the game (its own enemies,
    /// hazards, hunger): the same path the engine's own damage takes. The health falls by
    /// `amount` (not below 0), [`GameEvent::PlayerDamaged`] is reported with `source` (any text
    /// the game chooses: an enemy id, `"hunger"`), the sound-event name `player_damaged` is
    /// raised for the palette and the score, and the player's hurt feedback starts
    /// ([`CharacterController::hurt_flash`]; without a place the HUD shows a full ring, see
    /// [`GameSession::damage_player_from`] for a direction). When the health reaches 0 the player
    /// dies at once as from any other cause, with `source` as the killer
    /// ([`GameEvent::PlayerCaught`] `by_actor_id`; Game Over, or a down player with guests or
    /// with [`GameSession::death_ends_game`] off).
    ///
    /// Returns the health removed. Nothing happens and 0 is returned for an `amount` that is not
    /// finite and positive, a player that does not exist or is down, and while the session is
    /// not `Playing`. Call it from `before_step`, `on_tick` or anywhere between steps; the events
    /// are in the output of the next [`GameSession::step`] (also when the hit ended the game).
    pub fn damage_player(&mut self, player: usize, amount: f32, source: &str) -> f32 {
        self.damage_player_at(player, amount, source, None)
    }

    /// [`GameSession::damage_player`] with the place the damage came from: `pos` in `cell`'s
    /// chart (the attacker's position). It is reported in [`GameEvent::PlayerDamaged`] and
    /// gives the hurt indicator its direction ([`GameSession::hurt_direction`]). A cell outside
    /// the world or a non-finite position counts as no place.
    pub fn damage_player_from(&mut self, player: usize, amount: f32, source: &str, cell: CellId, pos: [f32; 2]) -> f32 {
        let known = (cell as usize) < self.world.len() && pos[0].is_finite() && pos[1].is_finite();
        self.damage_player_at(player, amount, source, known.then_some((cell, pos)))
    }

    fn damage_player_at(&mut self, player: usize, amount: f32, source: &str, from: Option<(CellId, [f32; 2])>) -> f32 {
        if self.status != GameStatus::Playing || player >= self.player_count() || !amount.is_finite() {
            return 0.0;
        }
        let mut events = std::mem::take(&mut self.pending_events);
        let removed = self.hurt_player(player, amount, source, from, &mut events);
        if removed > 0.0 && self.player(player).health <= 0.0 {
            self.knock_down_between_steps(player, source, &mut events);
        }
        self.pending_events = events;
        removed
    }

    /// Kill player `player` on behalf of the game, whatever its health: the health becomes 0 and
    /// the player dies as from any other cause, with `by` as the killer
    /// ([`GameEvent::PlayerCaught`] `by_actor_id`): Game Over in a single-player session, a down
    /// player ([`GameEvent::PlayerDown`]) with guests or with [`GameSession::death_ends_game`]
    /// off. No [`GameEvent::PlayerDamaged`] is sent. Returns `false` (nothing happens) for a
    /// player that does not exist or is already down, and while the session is not `Playing`.
    /// The events are in the output of the next [`GameSession::step`].
    pub fn kill_player(&mut self, player: usize, by: &str) -> bool {
        if self.status != GameStatus::Playing || player >= self.player_count() || self.player(player).down {
            return false;
        }
        self.player_mut(player).health = 0.0;
        let mut events = std::mem::take(&mut self.pending_events);
        self.knock_down_between_steps(player, by, &mut events);
        self.pending_events = events;
        true
    }

    /// [`players::knock_down`] outside a step, with what the end of a step would do after it:
    /// the HUD and post state of a Game Over, and a conversation of a down owner closed.
    fn knock_down_between_steps(&mut self, player: usize, by: &str, events: &mut Vec<GameEvent>) {
        players::knock_down(
            &mut self.player,
            &mut self.guests,
            &mut self.status,
            self.death_ends_game,
            player,
            by.to_string(),
            events,
        );
        if self.status == GameStatus::GameOver {
            self.hud.status = GameStatus::GameOver;
            self.post.snow = 0.85;
        }
        self.close_dialogue_of_down_owner();
    }

    /// Direction the last hit on player `player` came from, as a screen angle in radians
    /// clockwise from straight ahead: 0 = ahead, `PI / 2` = from the right, `PI` (or `-PI`) =
    /// from behind, negative = from the left; in `-PI..=PI`. Measured from the player's heading
    /// (`pose.yaw`, which the first-person and the built-in third-person camera look along) to
    /// the source ([`CharacterController::hurt_source`]) as the player sees it now, through
    /// portals and mirrored charts. `None` when the flash is over, the hit had no place, the
    /// place is not in the player's sight neighbourhood (`sight_depth`, `sight_max_cells`), or it
    /// is where the player stands.
    pub fn hurt_direction(&self, player: usize) -> Option<f32> {
        if player >= self.player_count() {
            return None;
        }
        let p = self.player(player);
        let (cell, pos) = p.hurt_source()?;
        if (p.pose.cell as usize) >= self.world.len() || (cell as usize) >= self.world.len() {
            return None;
        }
        let at = if cell == p.pose.cell {
            pos
        } else {
            let sight = unfold(&self.world, p.pose.cell, self.sight_depth, self.sight_max_cells.max(1), pass_sight);
            sight.iter().find(|u| u.cell == cell)?.to_root.point(pos)
        };
        let d = [at[0] - p.pose.x, at[1] - p.pose.y];
        if d[0].hypot(d[1]) < 1.0e-4 {
            return None;
        }
        // Yaw grows counter-clockwise in a plain chart and clockwise on screen in a mirrored one.
        let rel = d[1].atan2(d[0]) - p.pose.yaw;
        let clockwise = if p.pose.mirror { rel } else { -rel };
        let wrapped = (clockwise + PI).rem_euclid(TAU) - PI;
        wrapped.is_finite().then_some(wrapped)
    }
}
