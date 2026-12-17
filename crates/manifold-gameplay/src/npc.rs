//! Portal-Aware NPC Simulation, Branching Dialogue Trees & Quest Journal (`manifold-gameplay::npc`).
//!
//! Supports friendly, neutral, cautious, and hostile NPCs navigating both Euclidean and
//! Non-Euclidean (Möbius / TARDIS / multi-chart) worlds using the exact same `try_move` +
//! `walk_distances_to` portal locomotion primitives as the player.

use crate::GameEvent;
use manifold_core::consts::{BODY_H, BODY_R};
use manifold_core::march::clear_line;
use manifold_core::motion::{Body, try_move};
use manifold_core::rng::Rng;
use manifold_core::topo::Unfolded;
use manifold_core::validate::{can_walk, walk_distances_to};
use manifold_core::world::{
    DialogueNodeDef, NpcBehavior, NpcDisposition, NpcRole, NpcSpawnDef, NpcTuning, Pose, World,
};
use manifold_physics::{BodyId, DEFAULT_EXPLOSION_DAMAGE, NpcBlockers, PhysicsWorld, Projectile};
use manifold_ui::{UiDialogueChoice, UiDialogueView};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::f32::consts::PI;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuestStatus {
    Active,
    Completed,
}

/// Live entry in the player's Quest Journal.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct QuestEntry {
    pub id: String,
    pub title: String,
    pub objective: String,
    pub status: QuestStatus,
    pub reward_item: Option<String>,
}

/// Pointer into an active branching NPC conversation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ActiveNpcDialogue {
    pub npc_id: String,
    pub node_id: String,
    pub selected_choice: usize,
}

/// Runtime portal-aware Non-Player Character entity.
#[derive(Clone, Debug)]
pub struct NpcEntity {
    pub id: String,
    pub name: String,
    pub title: String,
    pub faction: String,
    pub role: NpcRole,
    pub disposition: NpcDisposition,
    pub behavior: NpcBehavior,
    pub pose: Pose,
    /// Spawn pose; `GuardPost` NPCs walk back here when the player is not near.
    pub home_pose: Pose,
    /// Height of the NPC's feet above the floor (hover height plus bob for flying NPCs).
    pub z_offset: f32,
    pub scale: f32,
    pub mesh_asset: String,
    pub health: f32,
    pub max_health: f32,
    pub move_speed: f32,
    pub interact_radius: f32,
    pub sight_range: f32,
    pub waypoints: Vec<Pose>,
    pub waypoint_idx: usize,
    pub dwell_timer: f32,
    pub greeting: String,
    pub dialogue: Vec<DialogueNodeDef>,
    pub quest_id: Option<String>,
    pub quest_title: Option<String>,
    pub quest_objective: Option<String>,
    pub voice_sfx: Option<String>,
    pub portrait_color: [u8; 3],
    pub alive: bool,
    pub anim_time: f32,
    /// Animation clip of `mesh_asset` to play, by name (`None` = clip 0). An unknown name plays
    /// clip 0 and is reported once in `GameSession::setup_warnings`.
    pub anim_clip: Option<String>,
    pub highlight_timer: f32,
    pub talked_count: u32,
    /// Seconds until the next melee hit or ranged shot.
    pub attack_cooldown: f32,
    pub body_id: Option<BodyId>,
    /// Walkable-path distance (cells) within which an out-of-sight hostile hunts the player.
    pub chase_cells: u32,
    /// Melee damage per hit.
    pub melee_damage: f32,
    /// Seconds between melee hits.
    pub attack_interval: f32,
    /// Distance (cells) a `Ranged` NPC tries to keep from the player.
    pub ranged_range: f32,
    /// Seconds between `Ranged` shots.
    pub ranged_cooldown: f32,
    pub projectile_speed: f32,
    pub projectile_damage: f32,
    pub projectile_radius: f32,
    pub projectile_explosion_radius: f32,
    /// Hover height above the floor (`0.0` = walking NPC).
    pub hover: f32,
    /// Hitbox cylinder radius in cells.
    pub hitbox_radius: f32,
    /// Hitbox cylinder height in cells.
    pub hitbox_height: f32,
    /// Seconds until a wandering NPC picks a new heading.
    pub wander_timer: f32,
    /// Current wander heading (radians, in the NPC's chart).
    pub wander_heading: f32,
    /// Seconds a chasing NPC keeps following the walk-distance path after a blocked beeline, so
    /// that beelining and path-following cannot alternate frame by frame.
    pub path_hold: f32,
    /// Seconds the current detour angle round a low prop stays committed.
    pub detour_timer: f32,
    /// Committed detour angle (radians, relative to the direction to the target; `0` = none).
    pub detour_angle: f32,
    /// Side (`1.0` or `-1.0`) the NPC prefers to go round props.
    pub detour_side: f32,
    /// Pitch and roll of the mesh after `pose.yaw` (a body that fell over, a banking flyer).
    /// Visual only: the hitbox stays an upright cylinder.
    pub tilt: manifold_assets::MeshTilt,
    /// Local multiplayer: the player a non-hostile `FollowPlayer` NPC follows (default 0; a
    /// player who is down or missing falls back to the nearest standing one).
    pub follow_player: usize,
    /// The physics body that stopped this NPC in the last step: a body with
    /// `RigidBody::blocks_npcs` it walked into (the one it overlapped most). `None` while nothing
    /// is in its way. See [`GameEvent::NpcBlocked`].
    pub blocked_by: Option<BodyId>,
    /// Seconds the NPC has been pressed against `blocked_by` without a break (0 when free).
    pub blocked_secs: f32,
    /// Seconds until [`GameEvent::NpcBlocked`] is sent again while the NPC stays blocked.
    pub blocked_event_timer: f32,
}

impl NpcEntity {
    pub fn from_spawn_def(def: &NpcSpawnDef) -> Self {
        let t: &NpcTuning = &def.tuning;
        let hover = t.hover.max(0.0);
        Self {
            id: def.id.clone(),
            name: def.name.clone(),
            title: def.title.clone(),
            faction: def.faction.clone(),
            role: def.role,
            disposition: def.disposition,
            behavior: def.behavior,
            pose: def.pose,
            home_pose: def.pose,
            z_offset: hover,
            scale: def.scale,
            mesh_asset: def.mesh_asset.clone(),
            health: def.health.max(1.0),
            max_health: def.health.max(1.0),
            move_speed: def.move_speed.clamp(0.2, 4.0),
            interact_radius: def.interact_radius.clamp(0.8, 4.5),
            sight_range: def.sight_range.clamp(1.5, 16.0),
            waypoints: def.waypoints.clone(),
            waypoint_idx: 0,
            dwell_timer: 0.0,
            greeting: def.greeting.clone(),
            dialogue: def.dialogue.clone(),
            quest_id: def.quest_id.clone(),
            quest_title: def.quest_title.clone(),
            quest_objective: def.quest_objective.clone(),
            voice_sfx: def.voice_sfx.clone(),
            portrait_color: def.portrait_color,
            alive: true,
            anim_time: 0.0,
            highlight_timer: 0.0,
            talked_count: 0,
            attack_cooldown: 0.0,
            body_id: None,
            chase_cells: t.chase_cells,
            melee_damage: t.melee_damage.max(0.0),
            attack_interval: t.attack_interval.max(0.05),
            ranged_range: t.ranged_range.max(0.5),
            ranged_cooldown: t.ranged_cooldown.max(0.05),
            projectile_speed: t.projectile_speed.max(0.5),
            projectile_damage: t.projectile_damage.max(0.0),
            projectile_radius: t.projectile_radius.clamp(0.01, 0.5),
            projectile_explosion_radius: t.projectile_explosion_radius.max(0.0),
            hover,
            hitbox_radius: t.hitbox_radius.unwrap_or_else(|| (0.20 * def.scale).clamp(0.14, 0.30)).max(0.05),
            hitbox_height: t.hitbox_height.unwrap_or_else(|| (0.95 * def.scale).clamp(0.55, 1.30)).max(0.1),
            wander_timer: 0.0,
            wander_heading: def.pose.yaw,
            anim_clip: None,
            path_hold: 0.0,
            detour_timer: 0.0,
            detour_angle: 0.0,
            detour_side: 1.0,
            tilt: manifold_assets::MeshTilt::NONE,
            follow_player: 0,
            blocked_by: None,
            blocked_secs: 0.0,
            blocked_event_timer: 0.0,
        }
    }

    pub fn disposition_color(&self) -> [u8; 3] {
        match self.disposition {
            NpcDisposition::Friendly => [64, 232, 158],
            NpcDisposition::Neutral => [138, 194, 242],
            NpcDisposition::Cautious => [248, 198, 72],
            NpcDisposition::Hostile => [246, 78, 86],
        }
    }

    pub fn role_display(&self) -> &'static str {
        match self.role {
            NpcRole::Villager => "Guide",
            NpcRole::QuestGiver => "Quest Giver",
            NpcRole::Merchant => "Merchant",
            NpcRole::Guard => "Guard",
            NpcRole::Companion => "Companion",
            NpcRole::Scholar => "Scholar",
            NpcRole::Hostile => "Hostile",
            NpcRole::Patrol => "Patrol",
        }
    }

    pub fn behavior_display(&self) -> &'static str {
        match self.behavior {
            NpcBehavior::Idle => "Idle",
            NpcBehavior::Wander => "Wandering",
            NpcBehavior::Patrol => "Patrolling",
            NpcBehavior::FollowPlayer => "Following",
            NpcBehavior::GuardPost => "On Guard",
            NpcBehavior::Flee => "Fleeing",
            NpcBehavior::ChaseHostile => "Pursuing",
            NpcBehavior::Ranged => "Sniping",
            NpcBehavior::Critter => "Roaming",
        }
    }

    /// The dialogue node with exactly this id (no fallback; see [`NpcEntity::start_node_id`]).
    pub fn dialogue_node(&self, node_id: &str) -> Option<&DialogueNodeDef> {
        self.dialogue.iter().find(|n| n.id == node_id)
    }

    /// The node a conversation opens on: `requested` if this NPC has it, else the first node.
    pub fn start_node_id(&self, requested: Option<&str>) -> String {
        requested
            .filter(|id| self.dialogue_node(id).is_some())
            .map(str::to_string)
            .or_else(|| self.dialogue.first().map(|n| n.id.clone()))
            .unwrap_or_else(|| "root".into())
    }

    /// Absolute feet height in the NPC's own cell chart (floor plus `z_offset`).
    pub fn feet_z(&self, world: &World) -> f32 {
        if (self.pose.cell as usize) >= world.len() {
            return self.z_offset;
        }
        world.cell(self.pose.cell).floor.at(self.pose.x, self.pose.y) + self.z_offset
    }

    pub fn build_dialogue_view(
        &self,
        node_id: &str,
        selected_choice: usize,
        collected_items: &BTreeSet<String>,
    ) -> UiDialogueView {
        let (body, choices) = if let Some(node) = self.dialogue_node(node_id) {
            let cs = node
                .choices
                .iter()
                .map(|c| {
                    let locked = c.require_item.as_ref().is_some_and(|item| !collected_items.contains(item));
                    UiDialogueChoice {
                        label: c.label.clone(),
                        locked,
                        requirement_hint: c.require_item.clone(),
                        tag_hint: None,
                    }
                })
                .collect();
            (node.text.clone(), cs)
        } else {
            let fallback = if self.greeting.is_empty() {
                format!("Greetings, traveler. I am {}.", self.name)
            } else {
                self.greeting.clone()
            };
            (fallback, Vec::new())
        };

        UiDialogueView {
            npc_id: self.id.clone(),
            speaker_name: self.name.clone(),
            speaker_title: self.title.clone(),
            faction: self.faction.clone(),
            role_label: self.role_display().into(),
            disposition_label: self.disposition.as_str().into(),
            disposition_color: self.disposition_color(),
            portrait_color: self.portrait_color,
            body,
            choices,
            selected_choice,
        }
    }
}

/// Parameters of a projectile built by [`aim_projectile_at_player`].
#[derive(Clone, Debug, PartialEq)]
pub struct ShotSpec {
    /// Owner written into [`Projectile::owner_id`]; the projectile ignores bodies with this actor id
    /// and the session names this shooter when the player is hit (`"npc:<id>"` for NPCs).
    pub owner_id: String,
    pub speed: f32,
    pub damage: f32,
    pub radius: f32,
    pub gravity_scale: f32,
    pub explosion_radius: f32,
    pub explosion_force: f32,
    pub explosion_damage: f32,
    pub lifetime: f32,
    pub color: [f32; 3],
    pub tag: String,
    /// How far in front of the shooter (cells) the projectile spawns.
    pub muzzle_offset: f32,
}

impl Default for ShotSpec {
    fn default() -> Self {
        Self {
            owner_id: String::new(),
            speed: 6.5,
            damage: 12.0,
            radius: 0.05,
            gravity_scale: 0.0,
            explosion_radius: 0.0,
            explosion_force: 0.0,
            explosion_damage: DEFAULT_EXPLOSION_DAMAGE,
            lifetime: 2.5,
            color: [1.0, 0.18, 0.10],
            tag: "npc_bolt".into(),
            muzzle_offset: 0.25,
        }
    }
}

/// Build a projectile fired from `shooter` (muzzle at absolute height `muzzle_z` in the shooter's
/// chart) at the player (aim point at absolute height `target_z` in the player's chart).
///
/// `sight_from_player` is the player's unfolded neighbourhood
/// (`unfold(world, player.cell, depth, max_cells, pass_sight)`): the shooter's cell is located in
/// it, the shot is refused (`None`) unless [`clear_line`] reports an unobstructed line, and the
/// aim direction is converted back into the shooter's chart, so shots through rotated, mirrored
/// or height-offset portals fly straight at the player.
pub fn aim_projectile_at_player(
    world: &World,
    sight_from_player: &[Unfolded],
    shooter: Pose,
    muzzle_z: f32,
    player_pose: Pose,
    target_z: f32,
    spec: &ShotSpec,
) -> Option<Projectile> {
    if (shooter.cell as usize) >= world.len() || (player_pose.cell as usize) >= world.len() {
        return None;
    }
    let u = sight_from_player.iter().find(|u| u.cell == shooter.cell)?;
    let sp = u.to_root.point([shooter.x, shooter.y]);
    let sz = muzzle_z + u.to_root.dz;
    let target = [player_pose.x, player_pose.y, target_z];
    let d = [target[0] - sp[0], target[1] - sp[1], target[2] - sz];
    let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    if len < 1e-4 || !clear_line(world, player_pose.cell, target, [sp[0], sp[1], sz]) {
        return None;
    }
    let local_xy = u.to_root.inverse().dir([d[0], d[1]]);
    let dir = [local_xy[0] / len, local_xy[1] / len, d[2] / len];
    let off = spec.muzzle_offset.max(0.0);
    let yaw = dir[1].atan2(dir[0]);
    let mut pose = Pose::new(
        shooter.cell,
        (shooter.x + dir[0] * off).clamp(0.02, 0.98),
        (shooter.y + dir[1] * off).clamp(0.02, 0.98),
        yaw,
    );
    pose.mirror = shooter.mirror;
    Some(Projectile {
        id: 0,
        owner_id: spec.owner_id.clone(),
        pose,
        z: muzzle_z + dir[2] * off,
        vel: [dir[0] * spec.speed, dir[1] * spec.speed, dir[2] * spec.speed],
        radius: spec.radius,
        gravity_scale: spec.gravity_scale,
        damage: spec.damage,
        bounces_left: 0,
        restitution: 0.2,
        explosion_radius: spec.explosion_radius,
        explosion_force: spec.explosion_force,
        explosion_damage: spec.explosion_damage,
        explosion_splash_damage: manifold_physics::DEFAULT_SPLASH_DAMAGE,
        lifetime: spec.lifetime,
        color: spec.color,
        tag: spec.tag.clone(),
    })
}

/// Optional gameplay side-effect produced when stepping an NPC for one frame.
#[derive(Clone, Debug, Default)]
pub struct NpcStepOutcome {
    pub damaged_player: f32,
    /// Projectile fired this frame by a `Ranged` NPC (the session spawns it).
    pub fired: Option<Projectile>,
}

/// Everything an NPC needs to know about the player and the world for one step.
#[derive(Clone, Copy, Debug)]
pub struct NpcStepContext<'a> {
    pub world: &'a World,
    pub player_pose: Pose,
    /// Player feet height in the player's chart.
    pub player_z: f32,
    /// Walkable cell distance from every cell to the player's cell (`walk_distances_to`).
    pub dist_to_player: &'a [u32],
    /// The player's unfolded sight neighbourhood.
    pub sight_from_player: &'a [Unfolded],
    /// Whether the target player is currently crouching.
    pub player_crouching: bool,
    /// Horizontal speed of the target player in cells/s.
    pub player_speed: f32,
    pub dt: f32,
}

/// Where the player is relative to an NPC, measured in the player's unfolded view.
#[derive(Clone, Copy, Debug)]
struct PlayerView {
    dist: f32,
    /// Direction to the player in the NPC's chart (unnormalised).
    dir: [f32; 2],
    /// Unobstructed line from the NPC's eyes to the player's (or the same cell).
    los: bool,
}

fn player_view(npc: &NpcEntity, ctx: &NpcStepContext) -> Option<PlayerView> {
    let u = ctx.sight_from_player.iter().find(|u| u.cell == npc.pose.cell)?;
    let np = u.to_root.point([npc.pose.x, npc.pose.y]);
    let dx = ctx.player_pose.x - np[0];
    let dy = ctx.player_pose.y - np[1];
    let los = if npc.pose.cell == ctx.player_pose.cell {
        true
    } else {
        let eye = npc.feet_z(ctx.world) + u.to_root.dz + 0.7 * npc.scale.clamp(0.5, 2.0);
        clear_line(
            ctx.world,
            ctx.player_pose.cell,
            [ctx.player_pose.x, ctx.player_pose.y, ctx.player_z + 0.7],
            [np[0], np[1], eye],
        )
    };
    Some(PlayerView { dist: dx.hypot(dy), dir: u.to_root.inverse().dir([dx, dy]), los })
}

/// Advance one portal-aware NPC's animation, facing, locomotion and attacks for `ctx.dt` seconds.
pub fn step_npc_locomotion(
    npc: &mut NpcEntity,
    ctx: &NpcStepContext,
    is_talking: bool,
    rng: &mut Rng,
) -> NpcStepOutcome {
    let mut outcome = NpcStepOutcome::default();
    let world = ctx.world;
    let dt = ctx.dt;
    if !npc.alive || (npc.pose.cell as usize) >= world.len() {
        return outcome;
    }

    npc.highlight_timer = (npc.highlight_timer - dt).max(0.0);
    npc.attack_cooldown = (npc.attack_cooldown - dt).max(0.0);
    npc.dwell_timer = (npc.dwell_timer - dt).max(0.0);
    npc.path_hold = (npc.path_hold - dt).max(0.0);
    npc.detour_timer = (npc.detour_timer - dt).max(0.0);

    let view = player_view(npc, ctx);

    // If currently in conversation with the player, pause locomotion and face them smoothly!
    if is_talking {
        npc.anim_time += dt * 1.15;
        if let Some(v) = view {
            face(npc, v.dir, 8.0 * dt);
        }
        update_hover(npc);
        return outcome;
    }

    let mut moved_speed = 0.0f32;
    let body = Body { radius: BODY_R * 0.85, height: BODY_H };
    let hostile = npc.disposition == NpcDisposition::Hostile;
    let behavior = match npc.behavior {
        // A pacified chaser or marksman stops attacking and just watches the player.
        NpcBehavior::ChaseHostile | NpcBehavior::Ranged if !hostile => NpcBehavior::Idle,
        b => b,
    };

    match behavior {
        NpcBehavior::Idle => {
            if let Some(v) = view
                && v.dist < npc.interact_radius + 1.2
            {
                face(npc, v.dir, 5.5 * dt);
            }
        }
        NpcBehavior::GuardPost => {
            let player_near = view.is_some_and(|v| v.dist < npc.interact_radius + 1.2);
            let home = npc.home_pose;
            let at_home = npc.pose.cell == home.cell && (npc.pose.x - home.x).hypot(npc.pose.y - home.y) < 0.12;
            if player_near {
                if let Some(v) = view {
                    face(npc, v.dir, 5.5 * dt);
                }
            } else if !at_home {
                let spd = npc.move_speed * 0.85;
                if npc.pose.cell == home.cell {
                    let v = [home.x - npc.pose.x, home.y - npc.pose.y];
                    let len = v[0].hypot(v[1]).max(1e-4);
                    let step = spd.min(len / dt.max(1e-4));
                    move_npc_step(npc, world, [v[0] / len, v[1] / len], step, dt, body);
                } else {
                    let dist_home = walk_distances_to(world, &[home.cell]);
                    if let Some(target_xy) = next_portal_step_xy(world, npc.pose.cell, &dist_home) {
                        let v = [target_xy[0] - npc.pose.x, target_xy[1] - npc.pose.y];
                        let len = v[0].hypot(v[1]).max(1e-4);
                        move_npc_step(npc, world, [v[0] / len, v[1] / len], spd, dt, body);
                    }
                }
                moved_speed = spd;
            } else {
                npc.pose.yaw = lerp_angle(npc.pose.yaw, home.yaw, (3.0 * dt).min(1.0));
            }
        }
        NpcBehavior::FollowPlayer => {
            let mut move_vec: Option<[f32; 2]> = None;
            if let Some(v) = view {
                if v.dist > 1.15 {
                    let len = v.dir[0].hypot(v.dir[1]).max(1e-4);
                    move_vec = Some([v.dir[0] / len, v.dir[1] / len]);
                } else {
                    face(npc, v.dir, 5.0 * dt);
                }
            } else if let Some(target_xy) = next_portal_step_xy(world, npc.pose.cell, ctx.dist_to_player) {
                // Follow player across portal boundaries using shortest cell distance map!
                let vx = target_xy[0] - npc.pose.x;
                let vy = target_xy[1] - npc.pose.y;
                let len = vx.hypot(vy).max(1e-4);
                move_vec = Some([vx / len, vy / len]);
            }
            if let Some(dir) = move_vec {
                let spd = npc.move_speed;
                move_npc_step(npc, world, dir, spd, dt, body);
                moved_speed = spd;
            }
        }
        NpcBehavior::Patrol => {
            if !npc.waypoints.is_empty() && npc.dwell_timer <= 0.0 {
                let wp = npc.waypoints[npc.waypoint_idx % npc.waypoints.len()];
                if npc.pose.cell == wp.cell {
                    let vx = wp.x - npc.pose.x;
                    let vy = wp.y - npc.pose.y;
                    let d = vx.hypot(vy);
                    if d < 0.20 {
                        npc.waypoint_idx = (npc.waypoint_idx + 1) % npc.waypoints.len();
                        npc.dwell_timer = 1.6;
                    } else {
                        let spd = npc.move_speed * 0.85;
                        move_npc_step(npc, world, [vx / d, vy / d], spd, dt, body);
                        moved_speed = spd;
                    }
                } else if (wp.cell as usize) < world.len() {
                    let dist_wp = walk_distances_to(world, &[wp.cell]);
                    if let Some(target_xy) = next_portal_step_xy(world, npc.pose.cell, &dist_wp) {
                        let vx = target_xy[0] - npc.pose.x;
                        let vy = target_xy[1] - npc.pose.y;
                        let len = vx.hypot(vy).max(1e-4);
                        let spd = npc.move_speed * 0.85;
                        move_npc_step(npc, world, [vx / len, vy / len], spd, dt, body);
                        moved_speed = spd;
                    }
                }
            }
        }
        NpcBehavior::Wander => {
            // Heading and pauses are re-rolled on a timer, so the walk does not depend on frame rate.
            npc.wander_timer -= dt;
            if npc.wander_timer <= 0.0 {
                npc.wander_timer = rng.range_f32(0.6, 1.4);
                npc.wander_heading = npc.pose.yaw + rng.range_f32(-1.1, 1.1);
                if rng.range_f32(0.0, 1.0) < 0.22 {
                    npc.dwell_timer = rng.range_f32(1.2, 2.8);
                }
            }
            if npc.dwell_timer <= 0.0 {
                let ang = npc.wander_heading;
                let spd = npc.move_speed * 0.55;
                if move_npc_step(npc, world, [ang.cos(), ang.sin()], spd, dt, body) {
                    // Bumped into something: turn around on the next re-roll.
                    npc.wander_heading = npc.pose.yaw + PI;
                }
                moved_speed = spd;
            }
        }
        NpcBehavior::Flee => {
            if let Some(v) = view
                && v.dist < npc.sight_range
            {
                let len = v.dir[0].hypot(v.dir[1]).max(1e-4);
                let spd = npc.move_speed * 1.15;
                move_npc_step(npc, world, [-v.dir[0] / len, -v.dir[1] / len], spd, dt, body);
                moved_speed = spd;
            }
        }
        NpcBehavior::ChaseHostile => {
            let melee_reach = npc.hitbox_radius + BODY_R + 0.17;
            match view {
                Some(v) if v.los && v.dist < npc.sight_range => {
                    if v.dist < melee_reach {
                        face(npc, v.dir, 10.0 * dt);
                        if npc.attack_cooldown <= 0.0 {
                            npc.attack_cooldown = npc.attack_interval;
                            outcome.damaged_player = npc.melee_damage;
                        }
                    } else {
                        let spd = npc.move_speed * 1.25;
                        beeline_or_doorway(npc, ctx, v.dir, spd, body);
                        moved_speed = spd;
                    }
                }
                _ => {
                    let spd = npc.move_speed * 1.15;
                    if hunt_along_path(npc, ctx, spd, body) {
                        moved_speed = spd;
                    }
                }
            }
        }
        NpcBehavior::Ranged => match view {
            Some(v) if v.los && v.dist < npc.sight_range => {
                face(npc, v.dir, 10.0 * dt);
                let len = v.dir[0].hypot(v.dir[1]).max(1e-4);
                let spd = npc.move_speed;
                if v.dist > npc.ranged_range + 0.5 {
                    beeline_or_doorway(npc, ctx, v.dir, spd, body);
                    moved_speed = spd;
                } else if v.dist < (npc.ranged_range - 0.75).max(0.4) {
                    let yaw = npc.pose.yaw;
                    move_npc_step(npc, world, [-v.dir[0] / len, -v.dir[1] / len], spd * 0.8, dt, body);
                    npc.pose.yaw = yaw;
                    moved_speed = spd * 0.8;
                }
                if npc.attack_cooldown <= 0.0
                    && let Some(p) = npc_shot(npc, ctx)
                {
                    npc.attack_cooldown = npc.ranged_cooldown;
                    outcome.fired = Some(p);
                }
            }
            _ => {
                let spd = npc.move_speed;
                if hunt_along_path(npc, ctx, spd, body) {
                    moved_speed = spd;
                }
            }
        },
        NpcBehavior::Critter => {
            // Small-animal locomotion: yield smoothly when walked into, flee a fast-moving
            // player, approach a calm crouched player, and wander with pauses otherwise.
            let nudge_dist = npc.hitbox_radius + BODY_R + 0.25;
            let flee_range = npc.sight_range.min(4.5);
            let approach_range = npc.sight_range.min(4.0);
            let approach_stop = (npc.interact_radius * 0.65).max(nudge_dist + 0.15);
            let player_fast = ctx.player_speed.is_finite() && ctx.player_speed > 2.2;
            let player_calm = ctx.player_crouching && (!ctx.player_speed.is_finite() || ctx.player_speed < 0.75);

            if let Some(v) = view
                && v.los
                && v.dist < nudge_dist
            {
                let len = v.dir[0].hypot(v.dir[1]).max(1e-4);
                let away = [-v.dir[0] / len, -v.dir[1] / len];
                // Blend away + tangential sidestep so the critter slips out of the player's path.
                let tangent = [-away[1], away[0]];
                let d = [away[0] * 0.75 + tangent[0] * 0.66, away[1] * 0.75 + tangent[1] * 0.66];
                let d_len = d[0].hypot(d[1]).max(1e-4);
                let spd = npc.move_speed * 0.9;
                move_npc_step(npc, world, [d[0] / d_len, d[1] / d_len], spd, dt, body);
                npc.dwell_timer = 0.0;
                moved_speed = spd;
            } else if let Some(v) = view
                && v.los
                && player_fast
                && v.dist < flee_range
            {
                let len = v.dir[0].hypot(v.dir[1]).max(1e-4);
                let spd = npc.move_speed * 1.25;
                if move_npc_step(npc, world, [-v.dir[0] / len, -v.dir[1] / len], spd, dt, body) {
                    // Blocked behind: sidestep perpendicular to the threat.
                    move_npc_step(npc, world, [v.dir[1] / len, -v.dir[0] / len], spd, dt, body);
                }
                npc.dwell_timer = 0.0;
                moved_speed = spd;
            } else if let Some(v) = view
                && v.los
                && player_calm
                && v.dist < approach_range
            {
                if v.dist > approach_stop {
                    let spd = npc.move_speed * 0.55;
                    beeline_or_doorway(npc, ctx, v.dir, spd, body);
                    npc.dwell_timer = 0.0;
                    moved_speed = spd;
                } else {
                    face(npc, v.dir, 5.0 * dt);
                }
            } else {
                npc.wander_timer -= dt;
                if npc.wander_timer <= 0.0 {
                    npc.wander_timer = rng.range_f32(0.8, 1.8);
                    npc.wander_heading = npc.pose.yaw + rng.range_f32(-1.2, 1.2);
                    if rng.range_f32(0.0, 1.0) < 0.28 {
                        npc.dwell_timer = rng.range_f32(1.0, 2.5);
                    }
                }
                if npc.dwell_timer <= 0.0 {
                    let ang = npc.wander_heading;
                    let spd = npc.move_speed * 0.50;
                    if move_npc_step(npc, world, [ang.cos(), ang.sin()], spd, dt, body) {
                        npc.wander_heading = npc.pose.yaw + PI;
                    }
                    moved_speed = spd;
                } else if let Some(v) = view
                    && v.los
                    && v.dist < npc.interact_radius + 1.5
                {
                    face(npc, v.dir, 3.0 * dt);
                }
            }
        }
    }

    let anim_mult = if moved_speed > 0.1 {
        1.0 + moved_speed * 0.65
    } else if npc.highlight_timer > 0.0 {
        1.8
    } else {
        0.75
    };
    npc.anim_time += dt * anim_mult;
    update_hover(npc);
    outcome
}

/// Height of a ranged NPC's muzzle above its feet.
fn muzzle_height(npc: &NpcEntity) -> f32 {
    npc.hitbox_height * 0.6
}

/// The projectile a `Ranged` NPC fires at the player this frame, if it has a clear shot.
fn npc_shot(npc: &NpcEntity, ctx: &NpcStepContext) -> Option<Projectile> {
    let spec = ShotSpec {
        owner_id: format!("npc:{}", npc.id),
        speed: npc.projectile_speed,
        damage: npc.projectile_damage,
        radius: npc.projectile_radius,
        explosion_radius: npc.projectile_explosion_radius,
        explosion_force: if npc.projectile_explosion_radius > 0.0 { 10.0 } else { 0.0 },
        lifetime: (npc.sight_range * 1.5 / npc.projectile_speed).clamp(1.0, 6.0),
        muzzle_offset: npc.hitbox_radius + npc.projectile_radius + 0.03,
        ..ShotSpec::default()
    };
    aim_projectile_at_player(
        ctx.world,
        ctx.sight_from_player,
        npc.pose,
        npc.feet_z(ctx.world) + muzzle_height(npc),
        ctx.player_pose,
        ctx.player_z + 0.65,
        &spec,
    )
}

fn update_hover(npc: &mut NpcEntity) {
    npc.z_offset = if npc.hover > 0.0 { npc.hover + (npc.anim_time * 2.2).sin() * 0.04 } else { 0.0 };
}

fn face(npc: &mut NpcEntity, dir: [f32; 2], rate: f32) {
    let want_yaw = dir[1].atan2(dir[0]);
    npc.pose.yaw = lerp_angle(npc.pose.yaw, want_yaw, rate.min(1.0));
}

/// Step straight at the player when the straight line is walkable for the NPC; otherwise follow the
/// walk-distance path (through the doorways, steering round low props that do not block sight).
///
/// A beeline that still gets blocked (a door jamb) hands over to the path for `path_hold` seconds,
/// so the two behaviours cannot alternate every frame.
fn beeline_or_doorway(npc: &mut NpcEntity, ctx: &NpcStepContext, dir: [f32; 2], speed: f32, body: Body) {
    let len = dir[0].hypot(dir[1]).max(1e-4);
    let d = [dir[0] / len, dir[1] / len];
    let same_cell = npc.pose.cell == ctx.player_pose.cell;
    let target = if same_cell {
        Some([ctx.player_pose.x, ctx.player_pose.y])
    } else {
        next_portal_step_xy(ctx.world, npc.pose.cell, ctx.dist_to_player)
    };
    let hold = npc.path_hold > 0.0 || npc.detour_timer > 0.0;
    if let Some(t) = target
        && (hold || !straight_walkable(ctx.world, npc.pose, d, len.min(16.0), body))
    {
        steer_to(npc, ctx, t, speed, body);
        return;
    }
    let before = npc.pose;
    let blocked = move_npc_step(npc, ctx.world, d, speed, ctx.dt, body);
    if blocked
        && !same_cell
        && let Some(t) = target
    {
        npc.pose = before;
        npc.path_hold = 0.5;
        steer_to(npc, ctx, t, speed, body);
    }
}

/// True when a body walking from `pose` along `dir` (in the pose's chart) for `dist` cells is never
/// blocked and only crosses edges that [`can_walk`] allows. Portals are followed, so `dir` is
/// carried through rotation and mirroring.
fn straight_walkable(world: &World, pose: Pose, dir: [f32; 2], dist: f32, body: Body) -> bool {
    const STEP: f32 = 0.2;
    let (mut cell, mut p, mut d, mut left) = (pose.cell, [pose.x, pose.y], dir, dist);
    while left > 1e-4 {
        let s = left.min(STEP);
        let mv = try_move(world, cell, p, [d[0] * s, d[1] * s], body);
        if mv.blocked {
            return false;
        }
        if mv.cell != cell {
            let crossed =
                (0..4u8).any(|e| world.cell(cell).edges[e as usize].to == mv.cell && can_walk(world, cell, e));
            if !crossed {
                return false;
            }
            d = mv.xf.dir(d);
        }
        cell = mv.cell;
        p = mv.p;
        left -= s;
    }
    true
}

/// One step towards `target` (a point in the NPC's chart), going round whatever blocks the direct
/// line. A detour angle is committed for a short time so the NPC does not dither at a corner.
fn steer_to(npc: &mut NpcEntity, ctx: &NpcStepContext, target: [f32; 2], speed: f32, body: Body) {
    let base = (target[1] - npc.pose.y).atan2(target[0] - npc.pose.x);
    let probe =
        |pose: Pose, a: f32| straight_walkable(ctx.world, pose, [(base + a).cos(), (base + a).sin()], 0.4, body);
    if npc.detour_timer > 0.0 && probe(npc.pose, npc.detour_angle) {
        // keep the committed detour
    } else {
        npc.detour_angle = 0.0;
        if !probe(npc.pose, 0.0) {
            let side = npc.detour_side;
            'search: for s in [side, -side] {
                for deg in [35.0f32, 70.0, 105.0, 140.0] {
                    let a = s * deg.to_radians();
                    if probe(npc.pose, a) {
                        npc.detour_angle = a;
                        npc.detour_side = s;
                        npc.detour_timer = 0.45;
                        break 'search;
                    }
                }
            }
        }
    }
    let a = base + npc.detour_angle;
    move_npc_step(npc, ctx.world, [a.cos(), a.sin()], speed, ctx.dt, body);
}

/// Follow the walkable path to the player if it is at most `chase_cells` long. Returns whether
/// the NPC moved.
fn hunt_along_path(npc: &mut NpcEntity, ctx: &NpcStepContext, speed: f32, body: Body) -> bool {
    let d_cells = ctx.dist_to_player.get(npc.pose.cell as usize).copied().unwrap_or(u32::MAX);
    if d_cells > npc.chase_cells {
        return false;
    }
    if d_cells == 0 {
        // Same cell but no line of sight (a prop in the way): walk at the player and slide.
        let v = [ctx.player_pose.x - npc.pose.x, ctx.player_pose.y - npc.pose.y];
        let l = v[0].hypot(v[1]);
        if l < 1e-3 {
            return false;
        }
        move_npc_step(npc, ctx.world, [v[0] / l, v[1] / l], speed, ctx.dt, body);
        return true;
    }
    let Some(target) = next_portal_step_xy(ctx.world, npc.pose.cell, ctx.dist_to_player) else {
        return false;
    };
    let v = [target[0] - npc.pose.x, target[1] - npc.pose.y];
    let l = v[0].hypot(v[1]).max(1e-4);
    move_npc_step(npc, ctx.world, [v[0] / l, v[1] / l], speed, ctx.dt, body);
    true
}

/// Middle of the doorway (just past the edge) on the shortest walkable path down `dist_map`.
fn next_portal_step_xy(world: &World, cell: u32, dist_map: &[u32]) -> Option<[f32; 2]> {
    if (cell as usize) >= world.len() {
        return None;
    }
    let mut best_edge = None;
    let mut best_d = u32::MAX;
    for e in 0..4u8 {
        let edge = &world.cell(cell).edges[e as usize];
        if can_walk(world, cell, e) {
            let nd = dist_map.get(edge.to as usize).copied().unwrap_or(u32::MAX);
            if nd < best_d {
                best_d = nd;
                best_edge = Some(e);
            }
        }
    }
    best_edge.map(|e| match e {
        0 => [1.05, 0.5],
        1 => [0.5, 1.05],
        2 => [-0.05, 0.5],
        _ => [0.5, -0.05],
    })
}

/// Move one frame along `dir`; returns `true` when the move was blocked (slid or stopped).
fn move_npc_step(npc: &mut NpcEntity, world: &World, dir: [f32; 2], speed: f32, dt: f32, body: Body) -> bool {
    let want_yaw = dir[1].atan2(dir[0]);
    npc.pose.yaw = lerp_angle(npc.pose.yaw, want_yaw, (10.0 * dt).min(1.0));
    let mv = try_move(world, npc.pose.cell, [npc.pose.x, npc.pose.y], [dir[0] * speed * dt, dir[1] * speed * dt], body);
    npc.pose.cell = mv.cell;
    npc.pose.x = mv.p[0];
    npc.pose.y = mv.p[1];
    npc.pose.yaw = mv.xf.yaw(npc.pose.yaw);
    npc.pose.mirror ^= mv.xf.mirror;
    // Keep the wander heading in the current chart after a portal crossing.
    npc.wander_heading = mv.xf.yaw(npc.wander_heading);
    mv.blocked
}

/// Seconds between two [`GameEvent::NpcBlocked`] events of an NPC that stays blocked.
pub const NPC_BLOCKED_EVENT_SECS: f32 = 0.5;

/// After an NPC's step from `before`: push it out of the bodies that stop NPCs
/// (`RigidBody::blocks_npcs`), keep its `blocked_by` / `blocked_secs` and report
/// [`GameEvent::NpcBlocked`]. A long step is retraced in pieces
/// (`PhysicsWorld::sweep_npc_against_bodies`), so a fast NPC or a long frame does not carry it
/// through a thin body. `blockers` are the bodies that stop NPCs
/// (`PhysicsWorld::npc_blockers`, gathered once per step); without one nothing is looked at and
/// the NPC moves exactly as it always did.
pub(crate) fn settle_against_bodies(
    npc: &mut NpcEntity,
    before: Pose,
    world: &World,
    physics: &PhysicsWorld,
    blockers: &NpcBlockers,
    dt: f32,
    events: &mut Vec<GameEvent>,
) {
    npc.blocked_event_timer = (npc.blocked_event_timer - dt).max(0.0);
    let blocker = if !blockers.is_empty() && npc.alive && (npc.pose.cell as usize) < world.len() {
        let walk = Body { radius: BODY_R * 0.85, height: BODY_H };
        let feet = npc.feet_z(world);
        let sep = physics.sweep_npc_against_bodies(
            world,
            blockers,
            before,
            npc.pose,
            feet,
            npc.hitbox_radius,
            npc.hitbox_height,
            walk,
            npc.body_id,
        );
        npc.pose = sep.pose;
        npc.wander_heading = sep.xf.yaw(npc.wander_heading);
        sep.blocked_by
    } else {
        None
    };
    let Some(body_id) = blocker else {
        npc.blocked_by = None;
        npc.blocked_secs = 0.0;
        return;
    };
    let switched = npc.blocked_by.is_some_and(|prev| prev != body_id);
    npc.blocked_secs = if npc.blocked_by == Some(body_id) { npc.blocked_secs + dt } else { 0.0 };
    npc.blocked_by = Some(body_id);
    if matches!(npc.behavior, NpcBehavior::Wander | NpcBehavior::Critter) {
        // As when it bumps into a wall: turn around on the next re-roll.
        npc.wander_heading = npc.pose.yaw + PI;
    }
    if switched || npc.blocked_event_timer <= 0.0 {
        npc.blocked_event_timer = NPC_BLOCKED_EVENT_SECS;
        events.push(GameEvent::NpcBlocked {
            npc_id: npc.id.clone(),
            body_id,
            actor_id: physics.body(body_id).and_then(|b| b.actor_id.clone()),
            cell: npc.pose.cell,
            pos: [npc.pose.x, npc.pose.y],
        });
    }
}

fn lerp_angle(a: f32, b: f32, t: f32) -> f32 {
    let mut diff = (b - a) % (2.0 * PI);
    if diff > PI {
        diff -= 2.0 * PI;
    } else if diff < -PI {
        diff += 2.0 * PI;
    }
    a + diff * t.clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use manifold_core::builder::WorldBuilder;
    use manifold_core::topo::{pass_sight, unfold};
    use manifold_core::world::{LevelMeta, NpcSpawnDef};

    fn critter_room() -> (World, NpcEntity) {
        let mut b = WorldBuilder::new();
        let p = b.grid(6, 6);
        let world = b.finish(LevelMeta::default());
        let def = NpcSpawnDef {
            id: "cat".into(),
            name: "Mittens".into(),
            title: String::new(),
            faction: String::new(),
            role: NpcRole::Companion,
            disposition: NpcDisposition::Friendly,
            behavior: NpcBehavior::Critter,
            pose: Pose::new(p.at(3, 3), 0.5, 0.5, 0.0),
            scale: 1.0,
            mesh_asset: "npc_guard".into(),
            health: 100.0,
            move_speed: 1.25,
            interact_radius: 1.85,
            sight_range: 8.0,
            waypoints: Vec::new(),
            greeting: String::new(),
            dialogue: Vec::new(),
            quest_id: None,
            quest_title: None,
            quest_objective: None,
            voice_sfx: None,
            portrait_color: [200, 200, 200],
            tuning: Default::default(),
        };
        let npc = NpcEntity::from_spawn_def(&def);
        (world, npc)
    }

    fn step_critter(world: &World, npc: &mut NpcEntity, player_pose: Pose, crouching: bool, speed: f32, steps: usize) {
        let dist = walk_distances_to(world, &[player_pose.cell]);
        let sight = unfold(world, player_pose.cell, 8, 64, pass_sight);
        let ctx = NpcStepContext {
            world,
            player_pose,
            player_z: 0.0,
            dist_to_player: &dist,
            sight_from_player: &sight,
            player_crouching: crouching,
            player_speed: speed,
            dt: 1.0 / 30.0,
        };
        let mut rng = Rng::new(42);
        for _ in 0..steps {
            step_npc_locomotion(npc, &ctx, false, &mut rng);
        }
    }

    fn dist_cells(world: &World, a: Pose, b: Pose) -> f32 {
        let sight = unfold(world, b.cell, 8, 64, pass_sight);
        let u = sight.iter().find(|u| u.cell == a.cell).unwrap();
        let ap = u.to_root.point([a.x, a.y]);
        (ap[0] - b.x).hypot(ap[1] - b.y)
    }

    #[test]
    fn critter_flees_sprinting_player_and_approaches_crouched_player() {
        let (world, mut fleeing) = critter_room();
        // In a 6x6 grid cell index is y*6 + x => (2,3) = 20, (3,3) = 21.
        let player = Pose::new(20, 0.5, 0.5, 0.0);
        let d0 = dist_cells(&world, fleeing.pose, player);
        step_critter(&world, &mut fleeing, player, false, 3.5, 20);
        let d_flee = dist_cells(&world, fleeing.pose, player);
        assert!(d_flee > d0 + 0.3, "critter should flee sprinting player: d0={d0}, d_flee={d_flee}");

        let (world, mut curious) = critter_room();
        let player_far = Pose::new(19, 0.5, 0.5, 0.0); // (1, 3), 2 cells from (3, 3)
        let d0 = dist_cells(&world, curious.pose, player_far);
        step_critter(&world, &mut curious, player_far, true, 0.0, 30);
        let d_approach = dist_cells(&world, curious.pose, player_far);
        assert!(
            d_approach < d0 - 0.2,
            "critter should approach crouched calm player: d0={d0}, d_approach={d_approach}"
        );

        // Yielding when walked into at close range.
        let (world, mut nudged) = critter_room();
        let player_close = Pose::new(21, 0.35, 0.5, 0.0);
        let d0 = dist_cells(&world, nudged.pose, player_close);
        step_critter(&world, &mut nudged, player_close, false, 0.5, 10);
        let d_nudged = dist_cells(&world, nudged.pose, player_close);
        assert!(d_nudged > d0 + 0.15, "critter should yield when walked into: d0={d0}, d_nudged={d_nudged}");
    }
}
