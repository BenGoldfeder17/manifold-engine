//! Path queries for agents a game moves itself, over the session's world and bodies.

use crate::GameSession;
use manifold_core::consts::STEP_MAX;
use manifold_core::motion::Body;
use manifold_core::nav::{NavOptions, NavPath, NavPoint, find_path};
use manifold_core::world::{CellId, Pose};
use manifold_physics::RigidBody;

impl GameSession {
    /// A path for `agent` from `from` to `to` through this session's world and round its
    /// physics bodies: `manifold_core::nav::find_path` with the bodies as obstacles
    /// (`PhysicsWorld::nav_blocker`), except debris, bodies that block neither the player nor
    /// NPCs (`blocks_player == false` and `blocks_npcs == false`: pickups) and the body of actor
    /// `ignore_actor` (the agent's own, when it has one).
    ///
    /// A body that stops the player only counts where it stands in the agent's way between step
    /// height (`STEP_MAX` above the floor) and its head, so the agent is routed over low ones
    /// as the player steps onto them (crates, actor colliders, NPC and stalker hitboxes, bodies
    /// the game added). A body that stops NPCs (`RigidBody::blocks_npcs`) counts at any height
    /// from the floor to the agent's head, low ones included, because
    /// `PhysicsWorld::separate_npc_from_blockers` stops an NPC at every such body that is not
    /// wholly below its feet or above its head: an agent moved against
    /// `PhysicsWorld::npc_blockers` is not sent into one, however low or thin (except on the
    /// short legs from `from` to the first grid node and from the last one to `to`, which
    /// `find_path` tests only at the node). A goal on a body is not
    /// reached: target a free spot beside it, or set `NavOptions::allow_partial`.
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
        let counts = |b: &RigidBody| ignore_actor.is_none() || b.actor_id.as_deref() != ignore_actor;
        let over_step =
            self.physics.nav_blocker(&self.world, &index, agent.radius, Some((STEP_MAX, agent.height)), |b| {
                b.blocks_player && counts(b)
            });
        // Only when a body stops NPCs: the second test then also looks at low bodies.
        let npc_walls = self.physics.any_body_blocks_npcs().then(|| {
            self.physics.nav_blocker(&self.world, &index, agent.radius, Some((0.0, agent.height)), |b| {
                b.blocks_npcs && counts(b)
            })
        });
        let blocked =
            |cell: CellId, pos: [f32; 2]| over_step(cell, pos) || npc_walls.as_ref().is_some_and(|npc| npc(cell, pos));
        let (start, goal) = (NavPoint::new(from.cell, [from.x, from.y]), NavPoint::new(to.cell, [to.x, to.y]));
        find_path(&self.world, start, goal, agent, opts, blocked)
    }
}
