//! Portal-Aware NPC Simulation, Branching Dialogue Trees & Quest Journal (`manifold-gameplay::npc`).
//!
//! Supports friendly, neutral, cautious, and hostile NPCs navigating both Euclidean and
//! Non-Euclidean (Möbius / TARDIS / multi-chart) worlds using the exact same `try_move` +
//! `walk_distances_to` portal locomotion primitives as the player.

use manifold_core::consts::{BODY_H, BODY_R};
use manifold_core::motion::{Body, try_move};
use manifold_core::rng::Rng;
use manifold_core::topo::{Unfolded, pass_walk};
use manifold_core::validate::walk_distances_to;
use manifold_core::world::{
    DialogueNodeDef, NpcBehavior, NpcDisposition, NpcRole, NpcSpawnDef, Pose, World,
};
use manifold_physics::BodyId;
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
    pub home_pose: Pose,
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
    pub highlight_timer: f32,
    pub talked_count: u32,
    pub attack_cooldown: f32,
    pub body_id: Option<BodyId>,
}

impl NpcEntity {
    pub fn from_spawn_def(def: &NpcSpawnDef) -> Self {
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
            z_offset: 0.0,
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
        }
    }

    pub fn dialogue_node(&self, node_id: &str) -> Option<&DialogueNodeDef> {
        self.dialogue
            .iter()
            .find(|n| n.id == node_id)
            .or_else(|| self.dialogue.first())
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
                    let locked = c
                        .require_item
                        .as_ref()
                        .is_some_and(|item| !collected_items.contains(item));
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

/// Optional gameplay side-effect produced when stepping an NPC for one frame.
pub struct NpcStepOutcome {
    pub damaged_player: f32,
}

/// Advance one portal-aware NPC's animation, facing, and locomotion for `dt` seconds.
pub fn step_npc_locomotion(
    npc: &mut NpcEntity,
    world: &World,
    player_pose: Pose,
    dist_to_player: &[u32],
    sight_from_player: &[Unfolded],
    is_talking: bool,
    dt: f32,
    rng: &mut Rng,
) -> NpcStepOutcome {
    let mut outcome = NpcStepOutcome {
        damaged_player: 0.0,
    };
    if !npc.alive || (npc.pose.cell as usize) >= world.len() {
        return outcome;
    }

    npc.highlight_timer = (npc.highlight_timer - dt).max(0.0);
    npc.attack_cooldown = (npc.attack_cooldown - dt).max(0.0);
    npc.dwell_timer = (npc.dwell_timer - dt).max(0.0);

    // Measure player direction & distance in unfolded space if visible/nearby
    let unfolded_rel = sight_from_player
        .iter()
        .find(|u| u.cell == npc.pose.cell)
        .map(|u| {
            let np = u.to_root.point([npc.pose.x, npc.pose.y]);
            let dx = player_pose.x - np[0];
            let dy = player_pose.y - np[1];
            let inv = u.to_root.inverse();
            let local_to_player = inv.dir([dx, dy]);
            (dx.hypot(dy), local_to_player)
        });

    // If currently in conversation with the player, pause locomotion and face them smoothly!
    if is_talking {
        npc.anim_time += dt * 1.15;
        if let Some((_, dir_xy)) = unfolded_rel {
            let want_yaw = dir_xy[1].atan2(dir_xy[0]);
            npc.pose.yaw = lerp_angle(npc.pose.yaw, want_yaw, (8.0 * dt).min(1.0));
        }
        return outcome;
    }

    let mut moved_speed = 0.0f32;
    let body = Body {
        radius: BODY_R * 0.85,
        height: BODY_H,
    };

    match npc.behavior {
        NpcBehavior::Idle | NpcBehavior::GuardPost => {
            if let Some((dist, dir_xy)) = unfolded_rel
                && dist < npc.interact_radius + 1.2
            {
                let want_yaw = dir_xy[1].atan2(dir_xy[0]);
                npc.pose.yaw = lerp_angle(npc.pose.yaw, want_yaw, (5.5 * dt).min(1.0));
            }
        }
        NpcBehavior::FollowPlayer => {
            let mut move_vec: Option<[f32; 2]> = None;
            if let Some((dist, dir_xy)) = unfolded_rel {
                if dist > 1.15 {
                    let len = dir_xy[0].hypot(dir_xy[1]).max(1e-4);
                    move_vec = Some([dir_xy[0] / len, dir_xy[1] / len]);
                } else {
                    let want_yaw = dir_xy[1].atan2(dir_xy[0]);
                    npc.pose.yaw = lerp_angle(npc.pose.yaw, want_yaw, (5.0 * dt).min(1.0));
                }
            } else {
                // Follow player across portal boundaries using shortest cell distance map!
                if let Some(target_xy) = next_portal_step_xy(world, npc.pose.cell, dist_to_player) {
                    let vx = target_xy[0] - npc.pose.x;
                    let vy = target_xy[1] - npc.pose.y;
                    let len = vx.hypot(vy).max(1e-4);
                    move_vec = Some([vx / len, vy / len]);
                }
            }
            if let Some(dir) = move_vec {
                let spd = npc.move_speed;
                move_npc_step(npc, world, dir, spd, dt, body);
                moved_speed = spd;
            }
        }
        NpcBehavior::Patrol => {
            if !npc.waypoints.is_empty() {
                if npc.dwell_timer <= 0.0 {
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
                    } else {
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
        }
        NpcBehavior::Wander => {
            if npc.dwell_timer <= 0.0 {
                let ang = npc.pose.yaw + rng.range_f32(-0.65, 0.65);
                let spd = npc.move_speed * 0.55;
                move_npc_step(npc, world, [ang.cos(), ang.sin()], spd, dt, body);
                moved_speed = spd;
                if rng.range_f32(0.0, 1.0) < 0.03 {
                    npc.dwell_timer = rng.range_f32(1.2, 2.8);
                }
            }
        }
        NpcBehavior::Flee => {
            if let Some((dist, dir_xy)) = unfolded_rel
                && dist < npc.sight_range
            {
                let len = dir_xy[0].hypot(dir_xy[1]).max(1e-4);
                let spd = npc.move_speed * 1.15;
                move_npc_step(npc, world, [-dir_xy[0] / len, -dir_xy[1] / len], spd, dt, body);
                moved_speed = spd;
            }
        }
        NpcBehavior::ChaseHostile => {
            if let Some((dist, dir_xy)) = unfolded_rel {
                if dist < 0.55 {
                    if npc.attack_cooldown <= 0.0 {
                        npc.attack_cooldown = 1.25;
                        outcome.damaged_player = 14.0;
                    }
                } else if dist < npc.sight_range {
                    let len = dir_xy[0].hypot(dir_xy[1]).max(1e-4);
                    let spd = npc.move_speed * 1.25;
                    move_npc_step(npc, world, [dir_xy[0] / len, dir_xy[1] / len], spd, dt, body);
                    moved_speed = spd;
                }
            } else if let Some(target_xy) = next_portal_step_xy(world, npc.pose.cell, dist_to_player)
            {
                let d_cells = dist_to_player
                    .get(npc.pose.cell as usize)
                    .copied()
                    .unwrap_or(u32::MAX);
                if d_cells <= 8 {
                    let vx = target_xy[0] - npc.pose.x;
                    let vy = target_xy[1] - npc.pose.y;
                    let len = vx.hypot(vy).max(1e-4);
                    let spd = npc.move_speed * 1.15;
                    move_npc_step(npc, world, [vx / len, vy / len], spd, dt, body);
                    moved_speed = spd;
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
    outcome
}

fn next_portal_step_xy(world: &World, cell: u32, dist_map: &[u32]) -> Option<[f32; 2]> {
    let mut best_edge = None;
    let mut best_d = u32::MAX;
    for e in 0..4u8 {
        let edge = &world.cell(cell).edges[e as usize];
        if pass_walk(edge) {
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

fn move_npc_step(npc: &mut NpcEntity, world: &World, dir: [f32; 2], speed: f32, dt: f32, body: Body) {
    let want_yaw = dir[1].atan2(dir[0]);
    npc.pose.yaw = lerp_angle(npc.pose.yaw, want_yaw, (10.0 * dt).min(1.0));
    let mv = try_move(
        world,
        npc.pose.cell,
        [npc.pose.x, npc.pose.y],
        [dir[0] * speed * dt, dir[1] * speed * dt],
        body,
    );
    npc.pose.cell = mv.cell;
    npc.pose.x = mv.p[0];
    npc.pose.y = mv.p[1];
    npc.pose.yaw = mv.xf.yaw(npc.pose.yaw);
    npc.pose.mirror ^= mv.xf.mirror;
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
