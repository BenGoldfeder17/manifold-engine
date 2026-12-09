//! Portal-aware 3D dynamic rigid bodies, swept projectiles, raycast hitboxes, radial explosions, and trigger volumes.

use crate::character::DEFAULT_GRAVITY;
use manifold_core::consts::mat;
use manifold_core::march::{Surf, march, snap_to_edge};
use manifold_core::solid::{cell_boxes, edge_blocks};
use manifold_core::topo::{V2, edge_coords, exit_edge, pass_sight, unfold, xf_of};
use manifold_core::world::{CellId, Pose, World};
use serde::{Deserialize, Serialize};

pub type BodyId = u32;
pub type ProjectileId = u32;

/// Analytic 3D collision volume for a dynamic or static rigid body.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ColliderShape {
    Sphere { radius: f32 },
    Cylinder { radius: f32, height: f32 },
    Box { half_extents: [f32; 3] },
}

impl ColliderShape {
    pub fn radius_xy(self) -> f32 {
        match self {
            Self::Sphere { radius } => radius,
            Self::Cylinder { radius, .. } => radius,
            Self::Box { half_extents } => half_extents[0].max(half_extents[1]),
        }
    }

    pub fn height(self) -> f32 {
        match self {
            Self::Sphere { radius } => radius * 2.0,
            Self::Cylinder { height, .. } => height,
            Self::Box { half_extents } => half_extents[2] * 2.0,
        }
    }
}

/// Portal-aware 3D rigid body (crates, barrels, bouncing orbs, actor hitboxes, pushable props).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RigidBody {
    pub id: BodyId,
    pub tag: String,
    pub actor_id: Option<String>,
    pub pose: Pose,
    /// Base elevation `z` in `pose.cell`'s vertical coordinate chart (feet / bottom of body).
    pub z: f32,
    pub vel: [f32; 3],
    pub ang_vel_yaw: f32,
    pub shape: ColliderShape,
    /// Mass in kg (`0.0` = static / immovable kinematic collider).
    pub mass: f32,
    /// Coefficient of restitution (`0.0` = dead stop, `0.85` = bouncy ball).
    pub restitution: f32,
    pub friction: f32,
    pub linear_damping: f32,
    pub gravity_scale: f32,
    pub grounded: bool,
    pub can_be_pushed: bool,
}

impl RigidBody {
    pub fn dynamic_prop(
        id: BodyId,
        actor_id: Option<String>,
        pose: Pose,
        z: f32,
        shape: ColliderShape,
        mass: f32,
        restitution: f32,
    ) -> Self {
        Self {
            id,
            tag: "prop".into(),
            actor_id,
            pose,
            z,
            vel: [0.0; 3],
            ang_vel_yaw: 0.0,
            shape,
            mass: mass.max(0.05),
            restitution: restitution.clamp(0.0, 0.96),
            friction: 0.65,
            linear_damping: 0.12,
            gravity_scale: 1.0,
            grounded: false,
            can_be_pushed: true,
        }
    }

    pub fn static_hitbox(
        id: BodyId,
        actor_id: Option<String>,
        pose: Pose,
        z: f32,
        shape: ColliderShape,
    ) -> Self {
        Self {
            id,
            tag: "hitbox".into(),
            actor_id,
            pose,
            z,
            vel: [0.0; 3],
            ang_vel_yaw: 0.0,
            shape,
            mass: 0.0,
            restitution: 0.1,
            friction: 0.8,
            linear_damping: 0.0,
            gravity_scale: 0.0,
            grounded: true,
            can_be_pushed: false,
        }
    }

    pub fn inv_mass(&self) -> f32 {
        if self.mass <= 1e-5 {
            0.0
        } else {
            1.0 / self.mass
        }
    }

    pub fn center_xyz(&self) -> [f32; 3] {
        [self.pose.x, self.pose.y, self.z + self.shape.height() * 0.5]
    }
}

/// Portal-crossing ballistic projectile (laser bolt, plasma grenade, rocket, thrown energy orb).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Projectile {
    pub id: ProjectileId,
    pub owner_id: String,
    pub pose: Pose,
    pub z: f32,
    pub vel: [f32; 3],
    pub radius: f32,
    pub gravity_scale: f32,
    pub damage: f32,
    pub bounces_left: u8,
    pub restitution: f32,
    pub explosion_radius: f32,
    pub explosion_force: f32,
    pub lifetime: f32,
    pub color: [f32; 3],
    pub tag: String,
}

/// Spatial sensor zone emitting enter/exit events when the player or physics bodies cross inside.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TriggerVolume {
    pub id: String,
    pub cell: CellId,
    pub pos: V2,
    pub radius: f32,
    pub once: bool,
    pub player_inside: bool,
    pub fired_count: u32,
    pub event_tag: String,
}

/// Events emitted during [`PhysicsWorld::step`].
#[derive(Clone, Debug, PartialEq)]
pub enum PhysicsEvent {
    BodyImpact {
        body_a: BodyId,
        body_b: Option<BodyId>,
        impact_speed: f32,
        cell: CellId,
        pos: [f32; 3],
    },
    BodyPortalMirrored {
        body_id: BodyId,
        mirrored: bool,
    },
    ProjectileBounced {
        projectile_id: ProjectileId,
        cell: CellId,
        pos: [f32; 3],
        normal: [f32; 3],
    },
    ProjectileHitWorld {
        projectile_id: ProjectileId,
        owner_id: String,
        cell: CellId,
        pos: [f32; 3],
        normal: [f32; 3],
        damage: f32,
        explosion_radius: f32,
        explosion_force: f32,
    },
    ProjectileHitBody {
        projectile_id: ProjectileId,
        owner_id: String,
        body_id: BodyId,
        actor_id: Option<String>,
        cell: CellId,
        pos: [f32; 3],
        damage: f32,
        explosion_radius: f32,
        explosion_force: f32,
    },
    ProjectileHitPlayer {
        projectile_id: ProjectileId,
        owner_id: String,
        damage: f32,
        cell: CellId,
        pos: [f32; 3],
    },
    TriggerEntered {
        trigger_id: String,
        event_tag: String,
        cell: CellId,
    },
    TriggerExited {
        trigger_id: String,
        event_tag: String,
        cell: CellId,
    },
}

/// Hit result from [`PhysicsWorld::cast_ray`] against both world geometry and dynamic rigid bodies across portals.
#[derive(Clone, Debug, PartialEq)]
pub struct PhysicsRayHit {
    pub cell: CellId,
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub dist: f32,
    pub surf: Surf,
    pub body_id: Option<BodyId>,
    pub actor_id: Option<String>,
    pub mirrored: bool,
}

/// Result of a radial portal-aware explosion impulse.
#[derive(Clone, Debug, PartialEq)]
pub struct ExplosionHit {
    pub body_id: Option<BodyId>,
    pub actor_id: Option<String>,
    pub is_player: bool,
    pub distance: f32,
    /// `0.0..=1.0` linear-quadratic blast attenuation factor.
    pub falloff: f32,
    pub impulse: [f32; 3],
}

/// Unified portal-aware 3D physics world owning dynamic rigid bodies, projectiles, and trigger volumes.
#[derive(Clone, Debug, Default)]
pub struct PhysicsWorld {
    pub gravity: f32,
    pub bodies: Vec<RigidBody>,
    pub projectiles: Vec<Projectile>,
    pub triggers: Vec<TriggerVolume>,
    next_body_id: BodyId,
    next_proj_id: ProjectileId,
}

impl PhysicsWorld {
    pub fn new() -> Self {
        Self {
            gravity: DEFAULT_GRAVITY,
            bodies: Vec::new(),
            projectiles: Vec::new(),
            triggers: Vec::new(),
            next_body_id: 1,
            next_proj_id: 1,
        }
    }

    pub fn add_body(&mut self, mut body: RigidBody) -> BodyId {
        let id = self.next_body_id;
        self.next_body_id += 1;
        body.id = id;
        self.bodies.push(body);
        id
    }

    pub fn remove_body(&mut self, id: BodyId) {
        self.bodies.retain(|b| b.id != id);
    }

    pub fn remove_body_by_actor(&mut self, actor_id: &str) {
        self.bodies
            .retain(|b| b.actor_id.as_deref() != Some(actor_id));
    }

    pub fn body(&self, id: BodyId) -> Option<&RigidBody> {
        self.bodies.iter().find(|b| b.id == id)
    }

    pub fn body_mut(&mut self, id: BodyId) -> Option<&mut RigidBody> {
        self.bodies.iter_mut().find(|b| b.id == id)
    }

    pub fn body_by_actor(&self, actor_id: &str) -> Option<&RigidBody> {
        self.bodies
            .iter()
            .find(|b| b.actor_id.as_deref() == Some(actor_id))
    }

    pub fn body_by_actor_mut(&mut self, actor_id: &str) -> Option<&mut RigidBody> {
        self.bodies
            .iter_mut()
            .find(|b| b.actor_id.as_deref() == Some(actor_id))
    }

    pub fn spawn_projectile(&mut self, mut proj: Projectile) -> ProjectileId {
        let id = self.next_proj_id;
        self.next_proj_id += 1;
        proj.id = id;
        self.projectiles.push(proj);
        id
    }

    pub fn add_trigger(&mut self, trigger: TriggerVolume) {
        self.triggers.push(trigger);
    }

    /// Apply an instantaneous impulse to a rigid body (if dynamic).
    pub fn apply_impulse(&mut self, id: BodyId, impulse: [f32; 3]) {
        if let Some(b) = self.body_mut(id) {
            let im = b.inv_mass();
            if im > 0.0 {
                b.vel[0] += impulse[0] * im;
                b.vel[1] += impulse[1] * im;
                b.vel[2] += impulse[2] * im;
                if impulse[2] > 0.05 {
                    b.grounded = false;
                }
            }
        }
    }

    /// Unfold a radial explosion across Euclidean doorways & Non-Euclidean portals, pushing all bodies & player!
    pub fn apply_radial_impulse(
        &mut self,
        world: &World,
        center_cell: CellId,
        center_pos: [f32; 3],
        radius: f32,
        force: f32,
        player_pose: Option<Pose>,
        player_z: f32,
    ) -> Vec<ExplosionHit> {
        let mut hits = Vec::new();
        if radius <= 0.01 || (center_cell as usize) >= world.len() {
            return hits;
        }
        let max_steps = (radius.ceil() as u32 + 2).min(8);
        let unfolded = unfold(world, center_cell, max_steps, 128, pass_sight);

        for body in &mut self.bodies {
            let Some(u) = unfolded.iter().find(|u| u.cell == body.pose.cell) else {
                continue;
            };
            let bc = body.center_xyz();
            let rp = u.to_root.point([bc[0], bc[1]]);
            let rz = bc[2] + u.to_root.dz;
            let dx = rp[0] - center_pos[0];
            let dy = rp[1] - center_pos[1];
            let dz = rz - center_pos[2];
            let dist = (dx * dx + dy * dy + dz * dz).sqrt();
            if dist >= radius {
                continue;
            }
            let falloff = (1.0 - dist / radius).powf(1.35);
            let inv_d = if dist > 1e-4 { 1.0 / dist } else { 0.0 };
            let dir_root = if dist > 1e-4 {
                [dx * inv_d, dy * inv_d, (dz * inv_d + 0.45).min(1.0)]
            } else {
                [0.0, 0.0, 1.0]
            };
            // Map blast direction from `center_cell` root chart back into `body.pose.cell`'s local chart!
            let from_root = u.to_root.inverse();
            let local_xy = from_root.dir([dir_root[0], dir_root[1]]);
            let imp = [
                local_xy[0] * force * falloff,
                local_xy[1] * force * falloff,
                dir_root[2] * force * falloff,
            ];
            let im = body.inv_mass();
            if im > 0.0 {
                body.vel[0] += imp[0] * im;
                body.vel[1] += imp[1] * im;
                body.vel[2] += imp[2] * im;
                body.grounded = false;
            }
            hits.push(ExplosionHit {
                body_id: Some(body.id),
                actor_id: body.actor_id.clone(),
                is_player: false,
                distance: dist,
                falloff,
                impulse: imp,
            });
        }

        if let Some(pp) = player_pose
            && let Some(u) = unfolded.iter().find(|u| u.cell == pp.cell)
        {
            let rp = u.to_root.point([pp.x, pp.y]);
            let rz = player_z + 0.45 + u.to_root.dz;
            let dx = rp[0] - center_pos[0];
            let dy = rp[1] - center_pos[1];
            let dz = rz - center_pos[2];
            let dist = (dx * dx + dy * dy + dz * dz).sqrt();
            if dist < radius {
                let falloff = (1.0 - dist / radius).powf(1.35);
                let inv_d = if dist > 1e-4 { 1.0 / dist } else { 0.0 };
                let from_root = u.to_root.inverse();
                let local_xy = from_root.dir([dx * inv_d, dy * inv_d]);
                let imp = [
                    local_xy[0] * force * falloff * 0.65,
                    local_xy[1] * force * falloff * 0.65,
                    (0.35 + dz * inv_d).clamp(0.2, 1.0) * force * falloff * 0.55,
                ];
                hits.push(ExplosionHit {
                    body_id: None,
                    actor_id: Some("player".into()),
                    is_player: true,
                    distance: dist,
                    falloff,
                    impulse: imp,
                });
            }
        }
        hits
    }

    /// Cast a 3D ray through portals against both world geometry (`march`) AND all rigid body hitboxes!
    pub fn cast_ray(
        &self,
        world: &World,
        start_cell: CellId,
        origin: [f32; 3],
        dir: [f32; 3],
        max_dist: f32,
        ignore_actor: Option<&str>,
    ) -> Option<PhysicsRayHit> {
        let len = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
        if len < 1e-8 || (start_cell as usize) >= world.len() {
            return None;
        }
        let d = [dir[0] / len, dir[1] / len, dir[2] / len];

        let world_hit = march(world, start_cell, origin, d, max_dist, 64);
        let mut best = if world_hit.surf != Surf::Miss {
            Some(PhysicsRayHit {
                cell: world_hit.cell,
                pos: world_hit.pos,
                normal: world_hit.n,
                dist: world_hit.t,
                surf: world_hit.surf,
                body_id: None,
                actor_id: None,
                mirrored: world_hit.mirrored,
            })
        } else {
            None
        };
        let mut best_t = best.as_ref().map(|h| h.dist).unwrap_or(max_dist);

        // Walk ray cell-by-cell through portals and test every RigidBody inside each visited cell!
        let mut cell = start_cell;
        let mut o = origin;
        let mut rd = d;
        let mut t_total = 0.0f32;
        let mut mirrored = false;

        for _ in 0..64 {
            if t_total >= best_t || (cell as usize) >= world.len() {
                break;
            }
            let tx = if rd[0] > 1e-9 {
                (1.0 - o[0]) / rd[0]
            } else if rd[0] < -1e-9 {
                -o[0] / rd[0]
            } else {
                1e9
            };
            let ty = if rd[1] > 1e-9 {
                (1.0 - o[1]) / rd[1]
            } else if rd[1] < -1e-9 {
                -o[1] / rd[1]
            } else {
                1e9
            };
            let (t_exit, exit_e) = if tx < ty {
                (tx.max(0.0), if rd[0] > 0.0 { 0u8 } else { 2u8 })
            } else {
                (ty.max(0.0), if rd[1] > 0.0 { 1u8 } else { 3u8 })
            };
            let seg_limit = t_exit.min(best_t - t_total);

            for b in &self.bodies {
                if b.pose.cell != cell {
                    continue;
                }
                if let Some(ign) = ignore_actor
                    && b.actor_id.as_deref() == Some(ign)
                {
                    continue;
                }
                if let Some((ht, hn)) = ray_body_intersect(o, rd, b, seg_limit) {
                    let abs_t = t_total + ht;
                    if abs_t < best_t {
                        best_t = abs_t;
                        best = Some(PhysicsRayHit {
                            cell,
                            pos: [o[0] + rd[0] * ht, o[1] + rd[1] * ht, o[2] + rd[2] * ht],
                            normal: hn,
                            dist: abs_t,
                            surf: Surf::Prop,
                            body_id: Some(b.id),
                            actor_id: b.actor_id.clone(),
                            mirrored,
                        });
                    }
                }
            }

            if t_total + t_exit >= best_t {
                break;
            }
            let edge = &world.cell(cell).edges[exit_e as usize];
            if !edge.linked() || !edge.kind.see_through() {
                break;
            }
            let p_edge = [o[0] + rd[0] * t_exit, o[1] + rd[1] * t_exit];
            let x = xf_of(exit_e, edge);
            let nxy = snap_to_edge(x.point(p_edge), edge.to_edge);
            let ndxy = x.dir([rd[0], rd[1]]);
            o = [nxy[0], nxy[1], o[2] + rd[2] * t_exit + edge.dz];
            rd = [ndxy[0], ndxy[1], rd[2]];
            t_total += t_exit;
            mirrored ^= edge.flip;
            cell = edge.to;
        }

        best
    }

    /// Advance all dynamic rigid bodies, body-vs-body + player-vs-body pushing, projectiles, and triggers by `dt`.
    pub fn step(
        &mut self,
        world: &World,
        player_pose: Pose,
        player_z: f32,
        player_vel: [f32; 3],
        player_radius: f32,
        player_height: f32,
        dt: f32,
    ) -> Vec<PhysicsEvent> {
        let dt = dt.clamp(0.0, 0.1);
        let mut events = Vec::new();
        if world.is_empty() || dt <= 1e-6 {
            return events;
        }

        // 1. Step every dynamic rigid body against walls, floors, ceilings, props, and portals
        let gravity = self.gravity;
        for body in &mut self.bodies {
            if body.inv_mass() == 0.0 || (body.pose.cell as usize) >= world.len() {
                continue;
            }
            step_rigid_body(world, body, gravity, dt, &mut events);
        }

        // 2. Player pushing dynamic rigid bodies (portal-unfolded around player!)
        if (player_pose.cell as usize) < world.len() {
            let unfolded = unfold(world, player_pose.cell, 2, 16, pass_sight);
            for body in &mut self.bodies {
                if !body.can_be_pushed || body.inv_mass() == 0.0 {
                    continue;
                }
                let Some(u) = unfolded.iter().find(|u| u.cell == body.pose.cell) else {
                    continue;
                };
                let b_root_xy = u.to_root.point([body.pose.x, body.pose.y]);
                let b_root_z = body.z + u.to_root.dz;
                let bh = body.shape.height();
                if player_z + player_height < b_root_z || b_root_z + bh < player_z {
                    continue;
                }
                let dx = b_root_xy[0] - player_pose.x;
                let dy = b_root_xy[1] - player_pose.y;
                let min_d = player_radius + body.shape.radius_xy();
                let d2 = dx * dx + dy * dy;
                if d2 < min_d * min_d {
                    let dist = d2.sqrt().max(1e-4);
                    let nx = dx / dist;
                    let ny = dy / dist;
                    let pen = min_d - dist;
                    let from_root = u.to_root.inverse();
                    let ldir = from_root.dir([nx, ny]);
                    // Push body smoothly out of overlap + impart player momentum
                    body.pose.x += ldir[0] * pen * 0.75;
                    body.pose.y += ldir[1] * pen * 0.75;
                    let p_speed = (player_vel[0] * nx + player_vel[1] * ny).max(0.8);
                    body.vel[0] += ldir[0] * p_speed * 0.65;
                    body.vel[1] += ldir[1] * p_speed * 0.65;
                    resolve_body_portal_crossings(world, body, &mut events);
                }
            }
        }

        // 3. Body-vs-Body elastic impulse collisions (same cell or across adjacent open portals)
        let n = self.bodies.len();
        for i in 0..n {
            for j in (i + 1)..n {
                let (left, right) = self.bodies.split_at_mut(j);
                let a = &mut left[i];
                let b = &mut right[0];
                let inv_sum = a.inv_mass() + b.inv_mass();
                if inv_sum <= 0.0 || a.pose.cell != b.pose.cell {
                    continue;
                }
                let ha = a.shape.height();
                let hb = b.shape.height();
                if a.z + ha < b.z || b.z + hb < a.z {
                    continue;
                }
                let dx = b.pose.x - a.pose.x;
                let dy = b.pose.y - a.pose.y;
                let min_d = a.shape.radius_xy() + b.shape.radius_xy();
                let d2 = dx * dx + dy * dy;
                if d2 < min_d * min_d {
                    let dist = d2.sqrt().max(1e-4);
                    let nx = dx / dist;
                    let ny = dy / dist;
                    let pen = min_d - dist;
                    let ima = a.inv_mass();
                    let imb = b.inv_mass();
                    let share_a = ima / inv_sum;
                    let share_b = imb / inv_sum;
                    a.pose.x -= nx * pen * share_a;
                    a.pose.y -= ny * pen * share_a;
                    b.pose.x += nx * pen * share_b;
                    b.pose.y += ny * pen * share_b;

                    let rvx = b.vel[0] - a.vel[0];
                    let rvy = b.vel[1] - a.vel[1];
                    let vn = rvx * nx + rvy * ny;
                    if vn < 0.0 {
                        let e = a.restitution.max(b.restitution);
                        let j_imp = -(1.0 + e) * vn / inv_sum;
                        a.vel[0] -= nx * j_imp * ima;
                        a.vel[1] -= ny * j_imp * ima;
                        b.vel[0] += nx * j_imp * imb;
                        b.vel[1] += ny * j_imp * imb;
                        if -vn > 0.65 {
                            events.push(PhysicsEvent::BodyImpact {
                                body_a: a.id,
                                body_b: Some(b.id),
                                impact_speed: -vn,
                                cell: a.pose.cell,
                                pos: [0.5 * (a.pose.x + b.pose.x), 0.5 * (a.pose.y + b.pose.y), a.z],
                            });
                        }
                    }
                }
            }
        }

        // 4. Step swept portal-crossing projectiles
        let mut keep = Vec::with_capacity(self.projectiles.len());
        let projectiles = std::mem::take(&mut self.projectiles);
        for mut proj in projectiles {
            proj.lifetime -= dt;
            if proj.lifetime <= 0.0 || (proj.pose.cell as usize) >= world.len() {
                continue;
            }
            proj.vel[2] -= self.gravity * proj.gravity_scale * dt;
            let step_vec = [proj.vel[0] * dt, proj.vel[1] * dt, proj.vel[2] * dt];
            let step_len =
                (step_vec[0] * step_vec[0] + step_vec[1] * step_vec[1] + step_vec[2] * step_vec[2])
                    .sqrt();
            if step_len < 1e-6 {
                keep.push(proj);
                continue;
            }
            let dir = [
                step_vec[0] / step_len,
                step_vec[1] / step_len,
                step_vec[2] / step_len,
            ];
            let ignore = if proj.owner_id.is_empty() {
                None
            } else {
                Some(proj.owner_id.as_str())
            };

            let mut hit_player = false;
            if proj.owner_id != "player" && proj.pose.cell == player_pose.cell {
                let pdx = player_pose.x - proj.pose.x;
                let pdy = player_pose.y - proj.pose.y;
                let pdz = (player_z + player_height * 0.5) - proj.z;
                let hit_r = player_radius + proj.radius + 0.08;
                if pdx * pdx + pdy * pdy < hit_r * hit_r && pdz.abs() < player_height * 0.6 {
                    events.push(PhysicsEvent::ProjectileHitPlayer {
                        projectile_id: proj.id,
                        owner_id: proj.owner_id.clone(),
                        damage: proj.damage,
                        cell: player_pose.cell,
                        pos: [proj.pose.x, proj.pose.y, proj.z],
                    });
                    hit_player = true;
                }
            }
            if hit_player {
                continue;
            }

            if let Some(hit) = self.cast_ray(
                world,
                proj.pose.cell,
                [proj.pose.x, proj.pose.y, proj.z],
                dir,
                step_len + proj.radius,
                ignore,
            ) {
                if let Some(bid) = hit.body_id {
                    // Impart ballistic knockback to struck rigid body!
                    let im_scale = 0.45 * (proj.damage / 25.0).clamp(0.4, 3.0);
                    self.apply_impulse(bid, [dir[0] * im_scale, dir[1] * im_scale, dir[2] * im_scale + 0.15]);
                    events.push(PhysicsEvent::ProjectileHitBody {
                        projectile_id: proj.id,
                        owner_id: proj.owner_id.clone(),
                        body_id: bid,
                        actor_id: hit.actor_id,
                        cell: hit.cell,
                        pos: hit.pos,
                        damage: proj.damage,
                        explosion_radius: proj.explosion_radius,
                        explosion_force: proj.explosion_force,
                    });
                    continue;
                } else if proj.bounces_left > 0 {
                    proj.bounces_left -= 1;
                    let vn = proj.vel[0] * hit.normal[0]
                        + proj.vel[1] * hit.normal[1]
                        + proj.vel[2] * hit.normal[2];
                    let e = proj.restitution.clamp(0.2, 0.95);
                    proj.vel[0] -= (1.0 + e) * vn * hit.normal[0];
                    proj.vel[1] -= (1.0 + e) * vn * hit.normal[1];
                    proj.vel[2] -= (1.0 + e) * vn * hit.normal[2];
                    proj.pose.cell = hit.cell;
                    proj.pose.x = (hit.pos[0] + hit.normal[0] * 0.02).clamp(0.01, 0.99);
                    proj.pose.y = (hit.pos[1] + hit.normal[1] * 0.02).clamp(0.01, 0.99);
                    proj.z = hit.pos[2] + hit.normal[2] * 0.02;
                    proj.pose.mirror ^= hit.mirrored;
                    events.push(PhysicsEvent::ProjectileBounced {
                        projectile_id: proj.id,
                        cell: hit.cell,
                        pos: hit.pos,
                        normal: hit.normal,
                    });
                    keep.push(proj);
                    continue;
                } else {
                    events.push(PhysicsEvent::ProjectileHitWorld {
                        projectile_id: proj.id,
                        owner_id: proj.owner_id.clone(),
                        cell: hit.cell,
                        pos: hit.pos,
                        normal: hit.normal,
                        damage: proj.damage,
                        explosion_radius: proj.explosion_radius,
                        explosion_force: proj.explosion_force,
                    });
                    continue;
                }
            }

            // Unobstructed advance with portal crossings
            proj.pose.x += step_vec[0];
            proj.pose.y += step_vec[1];
            proj.z += step_vec[2];
            for _ in 0..4 {
                let Some(e) = exit_edge([proj.pose.x, proj.pose.y]) else {
                    break;
                };
                let edge = &world.cell(proj.pose.cell).edges[e as usize];
                if !edge.linked() {
                    break;
                }
                let x = xf_of(e, edge);
                let np = x.point([proj.pose.x, proj.pose.y]);
                let nv = x.dir([proj.vel[0], proj.vel[1]]);
                proj.pose.x = np[0];
                proj.pose.y = np[1];
                proj.pose.yaw = x.yaw(proj.pose.yaw);
                proj.pose.mirror ^= edge.flip;
                proj.z += edge.dz;
                proj.vel[0] = nv[0];
                proj.vel[1] = nv[1];
                proj.pose.cell = edge.to;
            }
            keep.push(proj);
        }
        self.projectiles = keep;

        // 5. Evaluate portal-aware spatial TriggerVolumes against player
        if (player_pose.cell as usize) < world.len() && !self.triggers.is_empty() {
            let unfolded = unfold(world, player_pose.cell, 2, 16, pass_sight);
            for trig in &mut self.triggers {
                let inside = unfolded.iter().find(|u| u.cell == trig.cell).is_some_and(|u| {
                    let tp = u.to_root.point(trig.pos);
                    let dx = tp[0] - player_pose.x;
                    let dy = tp[1] - player_pose.y;
                    dx * dx + dy * dy <= trig.radius * trig.radius
                });
                if inside && !trig.player_inside {
                    trig.player_inside = true;
                    if !trig.once || trig.fired_count == 0 {
                        trig.fired_count += 1;
                        events.push(PhysicsEvent::TriggerEntered {
                            trigger_id: trig.id.clone(),
                            event_tag: trig.event_tag.clone(),
                            cell: trig.cell,
                        });
                    }
                } else if !inside && trig.player_inside {
                    trig.player_inside = false;
                    events.push(PhysicsEvent::TriggerExited {
                        trigger_id: trig.id.clone(),
                        event_tag: trig.event_tag.clone(),
                        cell: trig.cell,
                    });
                }
            }
        }

        events
    }
}

fn step_rigid_body(
    world: &World,
    body: &mut RigidBody,
    gravity: f32,
    dt: f32,
    events: &mut Vec<PhysicsEvent>,
) {
    let rad = body.shape.radius_xy().max(0.04);
    let height = body.shape.height().max(0.08);

    // Apply gravity & air damping
    body.vel[2] -= gravity * body.gravity_scale * dt;
    let damp = (1.0 - body.linear_damping * dt).clamp(0.5, 1.0);
    body.vel[0] *= damp;
    body.vel[1] *= damp;
    body.pose.yaw += body.ang_vel_yaw * dt;
    body.ang_vel_yaw *= (1.0 - 2.5 * dt).clamp(0.0, 1.0);

    let speed_xy = (body.vel[0] * body.vel[0] + body.vel[1] * body.vel[1]).sqrt();
    let steps = ((speed_xy * dt / (rad * 0.45)).ceil() as usize).clamp(1, 12);
    let sub_dt = dt / steps as f32;

    for _ in 0..steps {
        body.pose.x += body.vel[0] * sub_dt;
        body.pose.y += body.vel[1] * sub_dt;
        body.z += body.vel[2] * sub_dt;

        // Cross portals before checking wall slabs in the destination cell
        resolve_body_portal_crossings(world, body, events);

        let c = world.cell(body.pose.cell);

        // Floor & Ceiling planes
        let floor_z = c.floor.at(body.pose.x, body.pose.y);
        if body.z < floor_z {
            let impact = -body.vel[2];
            body.z = floor_z;
            if impact > 0.35 && body.restitution > 0.15 {
                body.vel[2] = impact * body.restitution;
                body.grounded = false;
                if impact > 0.85 {
                    events.push(PhysicsEvent::BodyImpact {
                        body_a: body.id,
                        body_b: None,
                        impact_speed: impact,
                        cell: body.pose.cell,
                        pos: [body.pose.x, body.pose.y, body.z],
                    });
                }
            } else {
                body.vel[2] = 0.0;
                body.grounded = true;
            }
            // Coulomb ground friction
            let fric = (1.0 - body.friction * 7.5 * sub_dt).clamp(0.0, 1.0);
            body.vel[0] *= fric;
            body.vel[1] *= fric;
        } else if body.z > floor_z + 0.015 {
            body.grounded = false;
        }

        if c.ceil_mat != mat::SKY {
            let ceil_z = c.ceil.at(body.pose.x, body.pose.y);
            if body.z + height > ceil_z {
                body.z = (ceil_z - height).max(floor_z);
                if body.vel[2] > 0.0 {
                    body.vel[2] = -body.vel[2] * body.restitution;
                }
            }
        }

        // Resolve circle/cylinder against all solid AABBs in the cell (walls, pillars, props)
        let boxes = cell_boxes(c);
        for b in boxes.as_slice() {
            if body.z + height <= b.lo[2] || body.z >= b.hi[2] {
                continue;
            }
            let cx = body.pose.x.clamp(b.lo[0], b.hi[0]);
            let cy = body.pose.y.clamp(b.lo[1], b.hi[1]);
            let dx = body.pose.x - cx;
            let dy = body.pose.y - cy;
            let d2 = dx * dx + dy * dy;
            if d2 < rad * rad {
                let (nx, ny, pen) = if d2 > 1e-8 {
                    let d = d2.sqrt();
                    (dx / d, dy / d, rad - d)
                } else {
                    // Center inside AABB: push along shallowest axis
                    let dl = (body.pose.x - b.lo[0]).abs();
                    let dr = (b.hi[0] - body.pose.x).abs();
                    let db = (body.pose.y - b.lo[1]).abs();
                    let dt_y = (b.hi[1] - body.pose.y).abs();
                    let m = dl.min(dr).min(db).min(dt_y);
                    if m == dl {
                        (-1.0, 0.0, dl + rad)
                    } else if m == dr {
                        (1.0, 0.0, dr + rad)
                    } else if m == db {
                        (0.0, -1.0, db + rad)
                    } else {
                        (0.0, 1.0, dt_y + rad)
                    }
                };
                body.pose.x += nx * pen;
                body.pose.y += ny * pen;
                let vn = body.vel[0] * nx + body.vel[1] * ny;
                if vn < 0.0 {
                    let e = body.restitution;
                    body.vel[0] -= (1.0 + e) * vn * nx;
                    body.vel[1] -= (1.0 + e) * vn * ny;
                    if -vn > 0.75 {
                        events.push(PhysicsEvent::BodyImpact {
                            body_a: body.id,
                            body_b: None,
                            impact_speed: -vn,
                            cell: body.pose.cell,
                            pos: [body.pose.x, body.pose.y, body.z + height * 0.5],
                        });
                    }
                }
            }
        }
    }

    if body.grounded && (body.vel[0] * body.vel[0] + body.vel[1] * body.vel[1]) < 1e-4 {
        body.vel[0] = 0.0;
        body.vel[1] = 0.0;
    }
}

fn resolve_body_portal_crossings(
    world: &World,
    body: &mut RigidBody,
    events: &mut Vec<PhysicsEvent>,
) {
    let height = body.shape.height().max(0.08);
    for _ in 0..4 {
        let Some(e) = exit_edge([body.pose.x, body.pose.y]) else {
            break;
        };
        let c = world.cell(body.pose.cell);
        let edge = &c.edges[e as usize];
        let (_, f) = edge_coords(e, [body.pose.x, body.pose.y]);
        if !edge.linked() || edge_blocks(c, e, f, body.z + 0.02, body.z + height - 0.02) {
            let s = snap_to_edge([body.pose.x, body.pose.y], e);
            body.pose.x = s[0].clamp(0.06, 0.94);
            body.pose.y = s[1].clamp(0.06, 0.94);
            if e == 0 || e == 2 {
                body.vel[0] = -body.vel[0] * body.restitution;
            } else {
                body.vel[1] = -body.vel[1] * body.restitution;
            }
            break;
        }
        let x = xf_of(e, edge);
        let np = x.point([body.pose.x, body.pose.y]);
        let nv = x.dir([body.vel[0], body.vel[1]]);
        body.pose.x = np[0];
        body.pose.y = np[1];
        body.pose.yaw = x.yaw(body.pose.yaw);
        body.vel[0] = nv[0];
        body.vel[1] = nv[1];
        body.z += edge.dz;
        if edge.flip {
            body.pose.mirror = !body.pose.mirror;
            body.ang_vel_yaw = -body.ang_vel_yaw;
            events.push(PhysicsEvent::BodyPortalMirrored {
                body_id: body.id,
                mirrored: body.pose.mirror,
            });
        }
        body.pose.cell = edge.to;
    }
}

fn ray_body_intersect(
    o: [f32; 3],
    d: [f32; 3],
    b: &RigidBody,
    t_max: f32,
) -> Option<(f32, [f32; 3])> {
    let rad = b.shape.radius_xy();
    let h = b.shape.height();
    let lo = [b.pose.x - rad, b.pose.y - rad, b.z];
    let hi = [b.pose.x + rad, b.pose.y + rad, b.z + h];

    let mut t_near = f32::NEG_INFINITY;
    let mut t_far = f32::INFINITY;
    let mut axis = 0usize;
    for i in 0..3 {
        if d[i].abs() < 1e-9 {
            if o[i] < lo[i] || o[i] > hi[i] {
                return None;
            }
        } else {
            let inv = 1.0 / d[i];
            let (mut t1, mut t2) = ((lo[i] - o[i]) * inv, (hi[i] - o[i]) * inv);
            if t1 > t2 {
                std::mem::swap(&mut t1, &mut t2);
            }
            if t1 > t_near {
                t_near = t1;
                axis = i;
            }
            t_far = t_far.min(t2);
        }
    }
    if t_near > t_far || t_far < 0.0 || t_near >= t_max {
        return None;
    }
    let t = t_near.max(0.0);
    let mut n = [0.0; 3];
    n[axis] = if d[axis] > 0.0 { -1.0 } else { 1.0 };
    Some((t, n))
}
