//! # Manifold Physics (`manifold-physics`)
//!
//! Portal-aware 3D physics engine for both Euclidean and Non-Euclidean manifolds:
//! - [`CharacterPhysics`] & [`step_character_physics`]: Gravity, jumping, coyote time, jump buffering,
//!   walkable prop stepping, open-sky vertical freedom, ceiling clamps, and seamless portal/lift crossing.
//! - [`PhysicsWorld`] & [`RigidBody`]: Sub-stepped 3D rigid bodies (spheres, cylinders, boxes) with
//!   wall/floor/prop collisions, restitution bouncing, friction, player pushing, body-vs-body impulses,
//!   and Non-Euclidean Möbius/portal velocity + chirality transforms.
//! - [`Projectile`] & [`PhysicsWorld::cast_ray`]: Continuous swept ballistic projectiles (with bounces
//!   and portal traversal) and unified world + actor hitbox raycasting.
//! - [`PhysicsWorld::apply_radial_impulse`]: Explosion shockwaves that propagate through open doorways
//!   and Non-Euclidean portals.
//! - [`TriggerVolume`]: Portal-aware spatial enter/exit trigger zones.

#![forbid(unsafe_code)]

pub mod character;
pub mod rigid;

pub use character::{
    CharacterMoveCmd, CharacterPhysics, CharacterStepResult, DEFAULT_GRAVITY, DEFAULT_JUMP_SPEED,
    ceiling_limit_at, step_character_physics, support_floor_at,
};
pub use rigid::{
    BodyId, ColliderShape, ExplosionHit, PhysicsEvent, PhysicsRayHit, PhysicsWorld, Projectile,
    ProjectileId, RigidBody, TriggerVolume,
};

#[cfg(test)]
mod tests {
    use super::*;
    use manifold_core::builder::WorldBuilder;
    use manifold_core::consts::mat;
    use manifold_core::world::{EdgeKind, GeometryMode, LevelMeta, Pose};

    fn make_mobius_portal_corridor() -> manifold_core::world::World {
        let mut b = WorldBuilder::new();
        let left = b.euclidean_room(3, 3, 0.0, 2.0, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
        let right = b.euclidean_room(3, 3, 0.0, 2.0, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
        // Glue left East(1) <-> right West(1) with `flip = true` (mirror chirality reversal!)
        b.link_ex(left.at(2, 1), 0, right.at(0, 1), 2, EdgeKind::Open, true, 0.0);
        b.finish(LevelMeta {
            name: "Physics Mobius Test".into(),
            geometry_mode: GeometryMode::NonEuclidean,
            spawn: Pose::new(left.at(1, 1), 0.5, 0.5, 0.0),
            ..LevelMeta::default()
        })
    }

    #[test]
    fn character_jumps_reaches_apex_and_lands_with_impact() {
        let world = make_mobius_portal_corridor();
        let mut pose = world.meta.spawn;
        let mut phys = CharacterPhysics::default();
        let mut max_z = 0.0f32;
        let mut saw_landing = false;

        for frame in 0..90 {
            let res = step_character_physics(
                &world,
                pose,
                &mut phys,
                &CharacterMoveCmd {
                    wish_vel_xy: [0.0, 0.0],
                    jump_pressed: frame == 0,
                    crouched: false,
                    radius: 0.18,
                },
                1.0 / 60.0,
            );
            pose = res.pose;
            max_z = max_z.max(phys.z);
            if res.landed_impact_speed > 1.0 {
                saw_landing = true;
            }
        }
        assert!(max_z > 0.50, "expected jump apex > 0.50 cells, got {max_z}");
        assert!(saw_landing, "expected character to land with measurable impact");
        assert!(phys.grounded);
    }

    #[test]
    fn rigid_body_bounces_crosses_mobius_portal_and_flips_chirality() {
        let world = make_mobius_portal_corridor();
        let mut pw = PhysicsWorld::new();
        let mut orb = RigidBody::dynamic_prop(
            0,
            Some("orb".into()),
            Pose::new(world.meta.spawn.cell, 0.5, 0.5, 0.0),
            0.55,
            ColliderShape::Sphere { radius: 0.12 },
            2.0,
            0.78,
        );
        orb.vel = [3.2, 0.25, 0.0]; // thrown East across the Möbius portal!
        let bid = pw.add_body(orb);

        let mut mirrored_event = false;
        let mut bounced_event = false;
        for _ in 0..90 {
            let evs = pw.step(&world, world.meta.spawn, 0.0, [0.0; 3], 0.18, 0.92, 1.0 / 60.0);
            for ev in evs {
                if matches!(ev, PhysicsEvent::BodyPortalMirrored { .. }) {
                    mirrored_event = true;
                }
                if matches!(ev, PhysicsEvent::BodyImpact { .. }) {
                    bounced_event = true;
                }
            }
        }
        let final_b = pw.body(bid).unwrap();
        assert!(mirrored_event, "rigid body crossing Möbius portal must mirror-flip!");
        assert!(bounced_event, "dropped rigid orb must emit floor/wall impact event!");
        assert!(final_b.pose.mirror);
        assert_ne!(final_b.pose.cell, world.meta.spawn.cell);
    }

    #[test]
    fn projectile_crosses_portal_hits_target_and_radial_explosion_pushes_bodies() {
        let world = make_mobius_portal_corridor();
        let mut pw = PhysicsWorld::new();
        // Place a target barrel in the right room (`cell 9 + 1*3 + 1 = 13`)
        let target_cell = 13u32;
        let barrel_id = pw.add_body(RigidBody::dynamic_prop(
            0,
            Some("barrel_1".into()),
            Pose::new(target_cell, 0.5, 0.5, 0.0),
            0.0,
            ColliderShape::Cylinder {
                radius: 0.18,
                height: 0.52,
            },
            12.0,
            0.25,
        ));
        // Fire a plasma bolt East from the left room (`cell 4`) straight through the portal!
        pw.spawn_projectile(Projectile {
            id: 0,
            owner_id: "player".into(),
            pose: Pose::new(world.meta.spawn.cell, 0.6, 0.5, 0.0),
            z: 0.30,
            vel: [10.0, 0.0, 0.0],
            radius: 0.05,
            gravity_scale: 0.0,
            damage: 50.0,
            bounces_left: 0,
            restitution: 0.5,
            explosion_radius: 2.5,
            explosion_force: 18.0,
            lifetime: 2.0,
            color: [1.0, 0.4, 0.1],
            tag: "plasma".into(),
        });

        let mut hit_target = false;
        for _ in 0..45 {
            let evs = pw.step(&world, world.meta.spawn, 0.0, [0.0; 3], 0.18, 0.92, 1.0 / 60.0);
            for ev in evs {
                if let PhysicsEvent::ProjectileHitBody { actor_id, cell, pos, explosion_radius, explosion_force, .. } = ev {
                    if actor_id.as_deref() == Some("barrel_1") {
                        hit_target = true;
                        let blasts = pw.apply_radial_impulse(&world, cell, pos, explosion_radius, explosion_force, None, 0.0);
                        assert!(!blasts.is_empty());
                    }
                }
            }
        }
        assert!(hit_target, "projectile must cross portal and strike barrel hitbox!");
        let barrel = pw.body(barrel_id).unwrap();
        assert!(barrel.vel[0].abs() + barrel.vel[1].abs() + barrel.vel[2].abs() > 0.2);
    }
}
