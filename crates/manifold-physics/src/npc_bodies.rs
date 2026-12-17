//! NPCs against rigid bodies: bodies with [`RigidBody::blocks_npcs`] stop walking and hovering
//! NPCs, the way [`PhysicsWorld::separate_player_from_bodies`] stops the player.
//!
//! An NPC moves against cell geometry first (`manifold_core::motion::try_move`) and is then
//! pushed out of every blocking body it overlaps; the caller learns which body was in its way.

use crate::rigid::{BodyId, ColliderShape, PhysicsWorld, RigidBody, circle_box_contact_xy, player_body_steps};
use manifold_core::motion::{Body as MotionBody, try_move};
use manifold_core::topo::{Xf, pass_sight, unfold};
use manifold_core::world::{Pose, World};

/// What [`PhysicsWorld::separate_npc_from_bodies`] did.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NpcSeparation {
    /// The pose after the push (the given pose when nothing was in the way).
    pub pose: Pose,
    /// The body the NPC overlapped most deeply, when it overlapped any.
    pub blocked_by: Option<BodyId>,
    /// The portal crossing of the push (`Xf::IDENTITY` when it stayed in its chart): map
    /// headings the caller keeps in the NPC's chart with `xf.yaw(..)`. `pose.yaw` and
    /// `pose.mirror` are already carried.
    pub xf: Xf,
}

impl PhysicsWorld {
    /// Set [`RigidBody::blocks_npcs`] of body `id`. Returns `false` when there is no such body.
    pub fn set_body_blocks_npcs(&mut self, id: BodyId, on: bool) -> bool {
        match self.body_mut(id) {
            Some(b) => {
                b.blocks_npcs = on;
                true
            }
            None => false,
        }
    }

    /// Whether any body stops NPCs ([`RigidBody::blocks_npcs`]; debris never does).
    pub fn any_body_blocks_npcs(&self) -> bool {
        self.bodies.iter().any(|b| b.blocks_npcs && !b.is_debris)
    }

    /// Whether `b` is a body an NPC whose own hitbox is `own_body` is stopped by.
    fn stops_npc(&self, b: &RigidBody, own_body: Option<BodyId>) -> bool {
        b.blocks_npcs && !b.is_debris && Some(b.id) != own_body && Some(b.id) != self.carried_body
    }

    /// Push an NPC's cylinder (`radius`, `height`, feet at absolute height `z` in `pose.cell`'s
    /// chart) out of every body with [`RigidBody::blocks_npcs`] it overlaps, sliding along walls
    /// and through portals with [`try_move`] as body `walk` (the body the NPC walks with).
    ///
    /// A box blocks its footprint turned with the body ([`circle_box_contact_xy`]); spheres and
    /// cylinders block a circle. A body is passed only by an NPC wholly above it (feet at or
    /// above its top) or wholly below it: unlike the player, an NPC does not step onto low
    /// bodies. Debris, the carried body and `own_body` (the NPC's own hitbox) never block.
    /// Bodies within two portal steps of the NPC's cell are looked at, and further when a
    /// blocking body's footprint reaches that far (up to eight steps), as for the player.
    ///
    /// Only the push out of the bodies happens here: the part of the NPC's step along a body's
    /// face is kept, so an NPC walking at an angle slides along a wall, and one walking straight
    /// at it stays in front of it.
    #[allow(clippy::too_many_arguments)]
    pub fn separate_npc_from_bodies(
        &self,
        world: &World,
        pose: Pose,
        z: f32,
        radius: f32,
        height: f32,
        walk: MotionBody,
        own_body: Option<BodyId>,
    ) -> NpcSeparation {
        let unmoved = NpcSeparation { pose, blocked_by: None, xf: Xf::IDENTITY };
        if (pose.cell as usize) >= world.len() {
            return unmoved;
        }
        let Some(depth) = self
            .bodies
            .iter()
            .filter(|b| self.stops_npc(b, own_body))
            .map(|b| player_body_steps(&b.shape, radius))
            .max()
        else {
            return unmoved;
        };
        let unfolded = if depth > 2 {
            let d = depth as usize;
            unfold(world, pose.cell, depth, 2 * d * (d + 1) + 1, pass_sight)
        } else {
            // 1 + 4 + 12: every distinct cell two portal steps can reach.
            unfold(world, pose.cell, 2, 17, pass_sight)
        };
        let mut push = [0.0f32; 2];
        let mut deepest: Option<(BodyId, f32)> = None;
        for b in self.bodies.iter().filter(|b| self.stops_npc(b, own_body)) {
            let steps = player_body_steps(&b.shape, radius);
            let Some(u) = unfolded.iter().find(|u| u.cell == b.pose.cell).filter(|u| u.depth <= steps) else {
                continue;
            };
            let b_xy = u.to_root.point([b.pose.x, b.pose.y]);
            let b_z = b.z + u.to_root.dz;
            // Flying over it or passing underneath it.
            if z >= b_z + b.shape.height() || z + height <= b_z {
                continue;
            }
            let (n, pen) = if let ColliderShape::Box { half_extents } = b.shape {
                let Some(contact) = circle_box_contact_xy(
                    [pose.x, pose.y],
                    radius,
                    b_xy,
                    u.to_root.yaw(b.pose.yaw),
                    [half_extents[0], half_extents[1]],
                ) else {
                    continue;
                };
                contact
            } else {
                let dx = pose.x - b_xy[0];
                let dy = pose.y - b_xy[1];
                let min_d = radius + b.shape.radius_xy();
                let d2 = dx * dx + dy * dy;
                if d2 >= min_d * min_d {
                    continue;
                }
                let dist = d2.sqrt();
                let n = if dist > 1e-4 { [dx / dist, dy / dist] } else { [-pose.yaw.cos(), -pose.yaw.sin()] };
                (n, min_d - dist)
            };
            if !pen.is_finite() || pen <= 1e-6 {
                continue;
            }
            push[0] += n[0] * pen;
            push[1] += n[1] * pen;
            if deepest.is_none_or(|(_, d)| pen > d) {
                deepest = Some((b.id, pen));
            }
        }
        let Some((blocker, _)) = deepest else {
            return unmoved;
        };
        let mut out = NpcSeparation { pose, blocked_by: Some(blocker), xf: Xf::IDENTITY };
        if push[0].abs() < 1e-6 && push[1].abs() < 1e-6 {
            // Pinched between bodies whose pushes cancel: it stays where it is.
            return out;
        }
        let mv = try_move(world, pose.cell, [pose.x, pose.y], push, walk);
        out.pose.cell = mv.cell;
        out.pose.x = mv.p[0];
        out.pose.y = mv.p[1];
        out.pose.yaw = mv.xf.yaw(pose.yaw);
        out.pose.mirror ^= mv.xf.mirror;
        out.xf = mv.xf;
        out
    }
}
