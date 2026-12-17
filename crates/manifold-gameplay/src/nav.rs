//! Path queries for agents a game moves itself, over the session's world and bodies.

use crate::GameSession;
use manifold_core::consts::STEP_MAX;
use manifold_core::motion::Body;
use manifold_core::nav::{NavOptions, NavPath, NavPoint, find_path};
use manifold_core::world::Pose;

impl GameSession {
    /// A path for `agent` from `from` to `to` through this session's world and round its
    /// physics bodies: `manifold_core::nav::find_path` with the bodies as obstacles
    /// (`PhysicsWorld::nav_blocker`). Every body counts that stands in the agent's way between
    /// step height and its head (crates, actor colliders, NPC and stalker hitboxes, bodies the
    /// game added), except debris, bodies that block neither the player nor NPCs
    /// (`blocks_player == false` and `blocks_npcs == false`: pickups) and the body of actor
    /// `ignore_actor` (the agent's own, when it has one). A body that stops only NPCs
    /// (`RigidBody::blocks_npcs`) is an obstacle too, so an agent moved against
    /// `PhysicsWorld::npc_blockers` is not sent into one. A goal on a body is not reached:
    /// target a free spot beside it, or set `NavOptions::allow_partial`.
    ///
    /// The poses' yaw and mirror are not used. For other obstacle rules call `find_path`
    /// with your own `blocked` test.
    pub fn find_path(
        &self,
        from: Pose,
        to: Pose,
        agent: Body,
        opts: &NavOptions,
        ignore_actor: Option<&str>,
    ) -> Option<NavPath> {
        let index = self.physics.body_index();
        let band = Some((STEP_MAX, agent.height));
        let blocked = self.physics.nav_blocker(&self.world, &index, agent.radius, band, |b| {
            (b.blocks_player || b.blocks_npcs) && (ignore_actor.is_none() || b.actor_id.as_deref() != ignore_actor)
        });
        let (start, goal) = (NavPoint::new(from.cell, [from.x, from.y]), NavPoint::new(to.cell, [to.x, to.y]));
        find_path(&self.world, start, goal, agent, opts, blocked)
    }
}
