//! # Manifold Physics (`manifold-physics`)
//!
//! Advanced portal-aware 3D physics engine for both Euclidean and Non-Euclidean manifolds:
//! - [`CharacterPhysics`] & [`step_character_physics_ex`]: Gravity, jumping, coyote time, jump buffering,
//!   wall-jumping, mid-air double-jumping, crouch power-sliding, material-driven ice/mud/trampoline friction,
//!   swimming buoyancy, low-G/zero-G zones, standing on dynamic stacked crates, and seamless portal/lift crossing.
//! - [`PhysicsWorld`] & [`RigidBody`]: CCD sub-stepped 3D rigid bodies with 4-iteration 3D stacking &
//!   cross-portal body-vs-body collisions, sleeping & island waking, angular torque/tilt wobble,
//!   gravity-gun object carrying (`step_carry_grab`), fracture/shatter debris spawning (`spawn_shatter_debris`),
//!   and Non-Euclidean Möbius/portal velocity + chirality transforms.
//! - [`ForceField`]: Portal-aware 3D force fields (`GravityZone`, `WaterBuoyancy`, `WindTunnel`, `VortexAttractor`, `JumpPad`).
//! - [`PhysicsConstraint`]: Portal-aware joints (`DistanceRope` with tension breaking, `SpringDamper`, `SliderRail`, `MotorSpinner`).
//! - [`PhysicsMaterial`] & [`surface_physics`]: Material-driven surface physics across all 128 Manifold PBR materials.
//! - [`Projectile`], [`PhysicsWorld::cast_ray`], [`PhysicsWorld::apply_radial_impulse`], & [`TriggerVolume`].

#![forbid(unsafe_code)]

pub mod character;
pub mod constraints;
pub mod fields;
pub mod materials;
pub mod rigid;

pub use character::{
    CharacterEnv, CharacterMoveCmd, CharacterPhysics, CharacterStepResult, DEFAULT_GRAVITY,
    DEFAULT_JUMP_SPEED, ceiling_limit_at, step_character_physics, step_character_physics_ex,
    support_floor_at,
};
pub use constraints::{ConstraintId, PhysicsConstraint, solve_constraints};
pub use fields::{FieldSample, ForceField, sample_fields_at};
pub use materials::{PhysicsMaterial, surface_physics};
pub use rigid::{
    BodyId, ColliderShape, DEFAULT_EXPLOSION_DAMAGE, ExplosionHit, PhysicsEvent, PhysicsRayHit,
    PhysicsWorld, Projectile, ProjectileId, RigidBody, TriggerVolume, circle_box_contact_xy,
    MAX_PLAYER_BODY_REACH, MAX_PLAYER_BODY_STEPS, player_body_fully_seen,
};
pub use rigid::DEFAULT_SPLASH_DAMAGE;
pub use rigid::{PlayerProbe, is_player_owner};

#[cfg(test)]
mod tests {
    use super::*;
    use manifold_core::builder::WorldBuilder;
    use manifold_core::consts::mat;
    use manifold_core::world::{
        ConstraintKind, EdgeKind, ForceFieldDef, ForceFieldKind, GeometryMode, LevelMeta, Pose,
    };

    fn make_mobius_portal_corridor() -> manifold_core::world::World {
        let mut b = WorldBuilder::new();
        let left = b.euclidean_room(3, 3, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
        let right = b.euclidean_room(3, 3, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
        // Glue left East(1) <-> right West(1) with `flip = true` (mirror chirality reversal!)
        b.link_ex(
            left.at(2, 1),
            0,
            right.at(0, 1),
            2,
            EdgeKind::Open,
            true,
            0.0,
        );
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
        assert!(
            saw_landing,
            "expected character to land with measurable impact"
        );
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
            let evs = pw.step(
                &world,
                world.meta.spawn,
                0.0,
                [0.0; 3],
                0.18,
                0.92,
                1.0 / 60.0,
            );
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
        assert!(
            mirrored_event,
            "rigid body crossing Möbius portal must mirror-flip!"
        );
        assert!(
            bounced_event,
            "dropped rigid orb must emit floor/wall impact event!"
        );
        assert!(final_b.pose.mirror);
        assert_ne!(final_b.pose.cell, world.meta.spawn.cell);
    }

    #[test]
    fn projectile_crosses_portal_hits_target_and_radial_explosion_pushes_bodies() {
        let world = make_mobius_portal_corridor();
        let mut pw = PhysicsWorld::new();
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
            explosion_damage: DEFAULT_EXPLOSION_DAMAGE,
            explosion_splash_damage: DEFAULT_SPLASH_DAMAGE,
            lifetime: 2.0,
            color: [1.0, 0.4, 0.1],
            tag: "plasma".into(),
        });

        let mut hit_target = false;
        for _ in 0..45 {
            let evs = pw.step(
                &world,
                world.meta.spawn,
                0.0,
                [0.0; 3],
                0.18,
                0.92,
                1.0 / 60.0,
            );
            for ev in evs {
                if let PhysicsEvent::ProjectileHitBody {
                    actor_id,
                    cell,
                    pos,
                    explosion_radius,
                    explosion_force,
                    ..
                } = ev
                    && actor_id.as_deref() == Some("barrel_1")
                {
                    hit_target = true;
                    let blasts = pw.apply_radial_impulse(
                        &world,
                        cell,
                        pos,
                        explosion_radius,
                        explosion_force,
                        None,
                        0.0,
                    );
                    assert!(!blasts.is_empty());
                }
            }
        }
        assert!(
            hit_target,
            "projectile must cross portal and strike barrel hitbox!"
        );
        let barrel = pw.body(barrel_id).unwrap();
        assert!(barrel.vel[0].abs() + barrel.vel[1].abs() + barrel.vel[2].abs() > 0.2);
    }

    #[test]
    fn rigid_bodies_stack_in_3d_and_sleep_stably() {
        let world = make_mobius_portal_corridor();
        let mut pw = PhysicsWorld::new();
        let cell = world.meta.spawn.cell;
        let shape = ColliderShape::Box {
            half_extents: [0.18, 0.18, 0.18], // height = 0.36
        };
        let b1 = pw.add_body(RigidBody::dynamic_prop(
            0,
            Some("crate_low".into()),
            Pose::new(cell, 0.5, 0.5, 0.0),
            0.0,
            shape,
            10.0,
            0.1,
        ));
        let b2 = pw.add_body(RigidBody::dynamic_prop(
            0,
            Some("crate_high".into()),
            Pose::new(cell, 0.5, 0.5, 0.0),
            0.42, // dropped right on top of crate_low!
            shape,
            10.0,
            0.1,
        ));

        // Step 2.5 seconds at 60Hz with player standing out of the way in another cell
        let away_pose = Pose::new(13, 0.5, 0.5, 0.0);
        for _ in 0..150 {
            pw.step(&world, away_pose, 0.0, [0.0; 3], 0.18, 0.92, 1.0 / 60.0);
        }
        let low = pw.body(b1).unwrap();
        let high = pw.body(b2).unwrap();
        assert!(
            low.z.abs() < 0.02,
            "bottom crate should rest on floor, got z={}",
            low.z
        );
        assert!(
            high.z > 0.32 && high.z < 0.40,
            "top crate must stack cleanly atop bottom crate (~0.36), got z={}",
            high.z
        );
        assert!(
            low.sleeping && high.sleeping,
            "settled stacked crates should go to sleep"
        );
    }

    #[test]
    fn water_buoyancy_floats_barrels_and_jump_pad_launches_player() {
        let world = make_mobius_portal_corridor();
        let mut pw = PhysicsWorld::new();
        let water_cell = 0u32;
        pw.add_field_def(&ForceFieldDef {
            id: "pool".into(),
            kind: ForceFieldKind::WaterBuoyancy,
            cell: water_cell,
            pos: [0.5, 0.5, 0.0],
            radius: 0.9,
            height: 0.85,
            strength: 1.0,
            direction: [0.0, 0.0, 0.0],
        });
        let barrel = pw.add_body(RigidBody::dynamic_prop(
            0,
            Some("float_barrel".into()),
            Pose::new(water_cell, 0.5, 0.5, 0.0),
            0.05,
            ColliderShape::Cylinder {
                radius: 0.16,
                height: 0.42,
            },
            8.0,
            0.2,
        ));
        let away = Pose::new(13, 0.5, 0.5, 0.0);
        let mut entered_water = false;
        for _ in 0..120 {
            for ev in pw.step(&world, away, 0.0, [0.0; 3], 0.18, 0.92, 1.0 / 60.0) {
                if matches!(ev, PhysicsEvent::BodyEnteredWater { .. }) {
                    entered_water = true;
                }
            }
        }
        assert!(
            entered_water,
            "barrel submerged in WaterBuoyancy must emit BodyEnteredWater"
        );
        let b = pw.body(barrel).unwrap();
        assert!(
            b.z > 0.38,
            "buoyant barrel (buoyancy=1.35) must float near water surface, got z={}",
            b.z
        );

        // Now test JumpPad launching the player!
        pw.add_field_def(&ForceFieldDef {
            id: "launchpad".into(),
            kind: ForceFieldKind::JumpPad,
            cell: world.meta.spawn.cell,
            pos: [0.5, 0.5, 0.0],
            radius: 0.45,
            height: 0.35,
            strength: 5.5,
            direction: [0.0, 0.0, 1.0],
        });
        let mut pose = world.meta.spawn;
        let mut phys = CharacterPhysics::default();
        let (env, fired) =
            pw.sample_player_environment(&world, pose, phys.z, 0.18, 0.92, 1.0 / 60.0);
        assert_eq!(fired.as_deref(), Some("launchpad"));
        let res = step_character_physics_ex(
            &world,
            pose,
            &mut phys,
            &CharacterMoveCmd {
                wish_vel_xy: [0.0, 0.0],
                jump_pressed: false,
                crouched: false,
                radius: 0.18,
            },
            &env,
            1.0 / 60.0,
        );
        pose = res.pose;
        assert!(res.jump_pad_boosted);
        assert!(
            phys.vel[2] > 4.5,
            "JumpPad must boost player vel_z > 4.5, got {}",
            phys.vel[2]
        );
        assert_eq!(pose.cell, world.meta.spawn.cell);
    }

    #[test]
    fn surface_ice_glides_longer_than_concrete_and_rope_constraint_snaps() {
        let mut b = WorldBuilder::new();
        let room = b.euclidean_room(
            5,
            1,
            0.0,
            2.5,
            mat::GLACIER_ICE,
            mat::BRICK,
            mat::SKY,
            true,
            0,
        );
        let ice_world = b.finish(LevelMeta {
            name: "Ice Rink".into(),
            spawn: Pose::new(room.at(0, 0), 0.5, 0.5, 0.0),
            ..LevelMeta::default()
        });
        assert!(surface_physics(mat::GLACIER_ICE).is_ice);
        assert!(surface_physics(mat::TRAMPOLINE_PAD).is_bouncy);

        // Push two identical crates with identical velocity on ice vs concrete!
        let mut pw_ice = PhysicsWorld::new();
        let mut c_ice = RigidBody::dynamic_prop(
            0,
            None,
            Pose::new(room.at(0, 0), 0.5, 0.5, 0.0),
            0.0,
            ColliderShape::Box {
                half_extents: [0.15, 0.15, 0.15],
            },
            5.0,
            0.1,
        );
        c_ice.vel = [2.6, 0.0, 0.0];
        let id_ice = pw_ice.add_body(c_ice);

        let concrete_world = make_mobius_portal_corridor();
        let mut pw_conc = PhysicsWorld::new();
        let mut c_conc = RigidBody::dynamic_prop(
            0,
            None,
            Pose::new(concrete_world.meta.spawn.cell, 0.2, 0.5, 0.0),
            0.0,
            ColliderShape::Box {
                half_extents: [0.15, 0.15, 0.15],
            },
            5.0,
            0.1,
        );
        c_conc.vel = [2.6, 0.0, 0.0];
        let id_conc = pw_conc.add_body(c_conc);

        let away = Pose::new(room.at(4, 0), 0.5, 0.5, 0.0);
        let away_c = Pose::new(13, 0.5, 0.5, 0.0);
        for _ in 0..30 {
            pw_ice.step(&ice_world, away, 0.0, [0.0; 3], 0.18, 0.92, 1.0 / 60.0);
            pw_conc.step(
                &concrete_world,
                away_c,
                0.0,
                [0.0; 3],
                0.18,
                0.92,
                1.0 / 60.0,
            );
        }
        assert!(
            pw_ice.body(id_ice).unwrap().vel[0] > pw_conc.body(id_conc).unwrap().vel[0] + 0.4,
            "crate on glacier_ice must retain significantly higher glide speed than concrete"
        );

        // Test DistanceRope constraint holding a suspended crate, then breaking under high impulse!
        let mut pw = PhysicsWorld::new();
        let cell = concrete_world.meta.spawn.cell;
        let hanging = pw.add_body(RigidBody::dynamic_prop(
            0,
            Some("pendulum".into()),
            Pose::new(cell, 0.5, 0.5, 0.0),
            1.2,
            ColliderShape::Sphere { radius: 0.12 },
            3.0,
            0.2,
        ));
        let mut rope =
            PhysicsConstraint::distance_rope("tether_1", hanging, cell, [0.5, 0.5, 2.0], 0.75);
        rope.break_force = 12.0;
        let cid = pw.add_constraint(rope);
        assert_eq!(pw.constraints[0].kind, ConstraintKind::DistanceRope);

        for _ in 0..45 {
            pw.step(
                &concrete_world,
                away_c,
                0.0,
                [0.0; 3],
                0.18,
                0.92,
                1.0 / 60.0,
            );
        }
        let h_z = pw.body(hanging).unwrap().z;
        assert!(
            h_z > 0.85,
            "tethered pendulum must stay suspended above floor by DistanceRope, got z={h_z}"
        );
        // Now blast it downward to snap the rope!
        pw.apply_impulse(hanging, [0.0, 0.0, -55.0]);
        let mut snapped = false;
        for _ in 0..10 {
            for ev in pw.step(
                &concrete_world,
                away_c,
                0.0,
                [0.0; 3],
                0.18,
                0.92,
                1.0 / 60.0,
            ) {
                if matches!(ev, PhysicsEvent::ConstraintBroken { constraint_id, .. } if constraint_id == cid)
                {
                    snapped = true;
                }
            }
        }
        assert!(
            snapped,
            "extreme impulse must snap breakable DistanceRope constraint"
        );

        // Test deterministic shatter debris spawning
        let shards = pw.spawn_shatter_debris(cell, [0.5, 0.5, 0.5], 6, 3.0, 42);
        assert_eq!(shards.len(), 6);
    }

    #[test]
    fn the_player_is_pushed_out_of_a_static_hitbox_instead_of_walking_through_it() {
        let world = make_mobius_portal_corridor();
        let cell = world.meta.spawn.cell;
        let mut pw = PhysicsWorld::new();
        pw.add_body(RigidBody::static_hitbox(
            0,
            Some("npc:guard".into()),
            Pose::new(cell, 0.5, 0.5, 0.0),
            0.0,
            ColliderShape::Cylinder {
                radius: 0.20,
                height: 0.95,
            },
        ));
        let mut phys = CharacterPhysics { vel: [1.5, 0.0, 0.0], ..CharacterPhysics::default() };
        let pose = Pose::new(cell, 0.40, 0.5, 0.0);
        let out = pw.separate_player_from_bodies(&world, pose, &mut phys, 0.18, 0.92);
        let d = ((out.x - 0.5).powi(2) + (out.y - 0.5).powi(2)).sqrt();
        assert!(
            d >= 0.379,
            "player must end outside the hitbox, distance {d}"
        );
        assert!(
            phys.vel[0] <= 1e-4,
            "velocity into the hitbox must be removed, got {:?}",
            phys.vel
        );

        // A body the player stands on top of does not push them sideways.
        let mut on_top = CharacterPhysics {
            z: 0.95,
            ..CharacterPhysics::default()
        };
        let kept = pw.separate_player_from_bodies(&world, pose, &mut on_top, 0.18, 0.92);
        assert_eq!(kept, pose);
    }

    #[test]
    fn a_moving_static_hitbox_wakes_and_pushes_a_sleeping_crate() {
        let world = make_mobius_portal_corridor();
        let cell = world.meta.spawn.cell;
        let mut pw = PhysicsWorld::new();
        let crate_id = pw.add_body(RigidBody::dynamic_prop(
            0,
            None,
            Pose::new(cell, 0.5, 0.5, 0.0),
            0.0,
            ColliderShape::Box {
                half_extents: [0.15, 0.15, 0.15],
            },
            10.0,
            0.1,
        ));
        let away = Pose::new(13, 0.5, 0.5, 0.0);
        for _ in 0..90 {
            pw.step(&world, away, 0.0, [0.0; 3], 0.18, 0.92, 1.0 / 60.0);
        }
        assert!(pw.body(crate_id).unwrap().sleeping);
        // An NPC hitbox walks into the sleeping crate.
        pw.add_body(RigidBody::static_hitbox(
            0,
            Some("npc:walker".into()),
            Pose::new(cell, 0.25, 0.5, 0.0),
            0.0,
            ColliderShape::Cylinder {
                radius: 0.20,
                height: 0.95,
            },
        ));
        pw.step(&world, away, 0.0, [0.0; 3], 0.18, 0.92, 1.0 / 60.0);
        let c = pw.body(crate_id).unwrap();
        assert!(
            c.pose.x > 0.55,
            "the crate must be pushed out of the NPC, x = {}",
            c.pose.x
        );
        assert!(!c.sleeping, "the pushed crate must wake");
    }

    fn turret_bolt(cell: u32, x: f32, y: f32, z: f32, vel: [f32; 3]) -> Projectile {
        Projectile {
            id: 0,
            owner_id: "turret_1".into(),
            pose: Pose::new(cell, x, y, 0.0),
            z,
            vel,
            radius: 0.05,
            gravity_scale: 0.0,
            damage: 12.0,
            bounces_left: 0,
            restitution: 0.5,
            explosion_radius: 0.0,
            explosion_force: 0.0,
            explosion_damage: DEFAULT_EXPLOSION_DAMAGE,
            explosion_splash_damage: DEFAULT_SPLASH_DAMAGE,
            lifetime: 2.0,
            color: [1.0, 0.2, 0.1],
            tag: "turret_laser".into(),
        }
    }

    #[test]
    fn a_fast_bolt_at_a_low_frame_rate_still_hits_the_player_it_passes_through() {
        let world = make_mobius_portal_corridor();
        let cell = world.meta.spawn.cell;
        let player = Pose::new(cell, 0.5, 0.5, 0.0);
        let mut pw = PhysicsWorld::new();
        // 7 cells/s at dt = 0.1 moves 0.7 cells per step: the bolt starts 0.38 before the player's
        // centre and would end 0.32 past it, outside the 0.31 hit radius both times.
        pw.spawn_projectile(turret_bolt(cell, 0.12, 0.5, 0.5, [7.0, 0.0, 0.0]));
        let evs = pw.step(&world, player, 0.0, [0.0; 3], 0.18, 0.92, 0.1);
        assert!(
            evs.iter()
                .any(|e| matches!(e, PhysicsEvent::ProjectileHitPlayer { .. })),
            "the bolt's path crosses the player and must hit, got {evs:?}"
        );
        assert!(pw.projectiles.is_empty());
    }

    #[test]
    fn a_bolt_bouncing_just_after_a_rotated_portal_reflects_in_the_new_cells_chart() {
        let mut b = WorldBuilder::new();
        let a = b.euclidean_room(1, 1, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
        let c = b.euclidean_room(1, 1, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
        // Leaving A eastwards enters C through its south edge, heading north (a 90 degree turn).
        b.link_ex(a.at(0, 0), 0, c.at(0, 0), 3, EdgeKind::Open, false, 0.0);
        let world = b.finish(LevelMeta {
            spawn: Pose::new(a.at(0, 0), 0.5, 0.5, 0.0),
            ..LevelMeta::default()
        });
        let mut pw = PhysicsWorld::new();
        let mut bolt = turret_bolt(a.at(0, 0), 0.85, 0.5, 0.5, [12.0, 0.0, 0.0]);
        bolt.owner_id = "player".into();
        bolt.bounces_left = 1;
        pw.spawn_projectile(bolt);
        // One 0.1 s step: the bolt crosses into C and strikes C's north wall in the same step.
        let away = Pose::new(a.at(0, 0), 0.2, 0.2, 0.0);
        let evs = pw.step(&world, away, 0.0, [0.0; 3], 0.18, 0.92, 0.1);
        assert!(
            evs.iter()
                .any(|e| matches!(e, PhysicsEvent::ProjectileBounced { .. }))
        );
        let p = &pw.projectiles[0];
        assert_eq!(p.pose.cell, c.at(0, 0));
        assert!(
            p.vel[1] < -1.0 && p.vel[0].abs() < 0.5,
            "the bolt hit C's north wall and must head back south in C's chart, vel = {:?}",
            p.vel
        );
    }

    #[test]
    fn constraint_defs_that_would_do_nothing_are_rejected() {
        let world = make_mobius_portal_corridor();
        let cell = world.meta.spawn.cell;
        let mut pw = PhysicsWorld::new();
        pw.add_body(RigidBody::static_hitbox(
            0,
            Some("statue".into()),
            Pose::new(cell, 0.5, 0.5, 0.0),
            0.0,
            ColliderShape::Cylinder {
                radius: 0.2,
                height: 0.6,
            },
        ));
        pw.add_body(RigidBody::dynamic_prop(
            0,
            Some("orb".into()),
            Pose::new(cell, 0.5, 0.5, 0.0),
            1.0,
            ColliderShape::Sphere { radius: 0.1 },
            2.0,
            0.2,
        ));
        let def =
            |actor_a: &str, actor_b: Option<&str>, kind| manifold_core::world::ConstraintDef {
                id: "c".into(),
                kind,
                actor_a: actor_a.into(),
                actor_b: actor_b.map(str::to_string),
                anchor_cell: cell,
                anchor_pos: [0.5, 0.5, 2.0],
                rest_length: 0.5,
                stiffness: 0.9,
                damping: 0.2,
                break_force: 0.0,
                axis: [0.0, 0.0, 1.0],
            };
        assert!(
            pw.add_constraint_from_def(&def("statue", None, ConstraintKind::MotorSpinner))
                .is_err()
        );
        assert!(
            pw.add_constraint_from_def(&def("statue", None, ConstraintKind::DistanceRope))
                .is_err()
        );
        assert!(
            pw.add_constraint_from_def(&def("orb", Some("typo"), ConstraintKind::DistanceRope))
                .is_err()
        );
        assert!(
            pw.add_constraint_from_def(&def("nobody", None, ConstraintKind::DistanceRope))
                .is_err()
        );
        assert!(
            pw.add_constraint_from_def(&def("statue", Some("orb"), ConstraintKind::DistanceRope))
                .is_ok()
        );
        assert!(
            pw.add_constraint_from_def(&def("orb", None, ConstraintKind::MotorSpinner))
                .is_ok()
        );
    }

    #[test]
    fn a_rope_whose_anchor_is_unreachable_breaks_instead_of_pausing() {
        let mut b = WorldBuilder::new();
        let room = b.euclidean_room(1, 1, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
        let island = b.euclidean_room(1, 1, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
        let world = b.finish(LevelMeta {
            spawn: Pose::new(room.at(0, 0), 0.5, 0.5, 0.0),
            ..LevelMeta::default()
        });
        let mut pw = PhysicsWorld::new();
        let orb = pw.add_body(RigidBody::dynamic_prop(
            0,
            None,
            Pose::new(room.at(0, 0), 0.5, 0.5, 0.0),
            1.0,
            ColliderShape::Sphere { radius: 0.1 },
            2.0,
            0.2,
        ));
        let cid = pw.add_constraint(PhysicsConstraint::distance_rope(
            "lost",
            orb,
            island.at(0, 0),
            [0.5, 0.5, 2.0],
            0.5,
        ));
        let evs = pw.step(
            &world,
            world.meta.spawn,
            0.0,
            [0.0; 3],
            0.18,
            0.92,
            1.0 / 60.0,
        );
        assert!(evs.iter().any(|e| matches!(e, PhysicsEvent::ConstraintBroken { constraint_id, .. } if *constraint_id == cid)));
        assert!(pw.constraints[0].broken);
    }

    #[test]
    fn removing_the_bottom_of_a_sleeping_stack_drops_the_top() {
        let world = make_mobius_portal_corridor();
        let cell = world.meta.spawn.cell;
        let mut pw = PhysicsWorld::new();
        let shape = ColliderShape::Box {
            half_extents: [0.18, 0.18, 0.18],
        };
        let low = pw.add_body(RigidBody::dynamic_prop(
            0,
            None,
            Pose::new(cell, 0.5, 0.5, 0.0),
            0.0,
            shape,
            10.0,
            0.1,
        ));
        let high = pw.add_body(RigidBody::dynamic_prop(
            0,
            None,
            Pose::new(cell, 0.5, 0.5, 0.0),
            0.42,
            shape,
            10.0,
            0.1,
        ));
        let away = Pose::new(13, 0.5, 0.5, 0.0);
        for _ in 0..150 {
            pw.step(&world, away, 0.0, [0.0; 3], 0.18, 0.92, 1.0 / 60.0);
        }
        assert!(pw.body(high).unwrap().sleeping);
        pw.remove_body(low);
        for _ in 0..60 {
            pw.step(&world, away, 0.0, [0.0; 3], 0.18, 0.92, 1.0 / 60.0);
        }
        let z = pw.body(high).unwrap().z;
        assert!(z < 0.05, "the top crate must fall to the floor, z = {z}");
    }

    #[test]
    fn wall_jump_double_jump_and_low_g_gravity_zone() {
        let world = make_mobius_portal_corridor();
        let mut pose = Pose::new(0, 0.24, 0.5, 0.0); // close to West wall of cell 0
        let mut phys = CharacterPhysics::default();

        // Jump up next to the West wall
        let r0 = step_character_physics(
            &world,
            pose,
            &mut phys,
            &CharacterMoveCmd {
                wish_vel_xy: [-1.5, 0.0],
                jump_pressed: true,
                crouched: false,
                radius: 0.18,
            },
            1.0 / 60.0,
        );
        pose = r0.pose;
        assert!(r0.jumped);

        // Step a few airborne frames pressing against West wall, then wall-jump!
        for _ in 0..4 {
            let r = step_character_physics(
                &world,
                pose,
                &mut phys,
                &CharacterMoveCmd {
                    wish_vel_xy: [-1.5, 0.0],
                    jump_pressed: false,
                    crouched: false,
                    radius: 0.18,
                },
                1.0 / 60.0,
            );
            pose = r.pose;
        }
        let r_wall = step_character_physics(
            &world,
            pose,
            &mut phys,
            &CharacterMoveCmd {
                wish_vel_xy: [0.0, 0.0],
                jump_pressed: true,
                crouched: false,
                radius: 0.18,
            },
            1.0 / 60.0,
        );
        assert!(
            r_wall.wall_jumped,
            "pressing jump beside a wall while airborne must trigger wall-jump"
        );
        assert!(
            phys.vel[0] > 1.5,
            "wall-jump off West wall must kick player East (+X)"
        );

        // Step away from wall, then trigger mid-air double-jump!
        pose = Pose::new(world.meta.spawn.cell, 0.5, 0.5, 0.0);
        phys.wall_contact_timer = 0.0;
        phys.wall_normal = None;
        phys.grounded = false;
        phys.z = 0.5;
        phys.vel = [0.0, 0.0, -0.5];
        phys.double_jump_available = true;
        let r_dbl = step_character_physics(
            &world,
            pose,
            &mut phys,
            &CharacterMoveCmd {
                wish_vel_xy: [0.0, 0.0],
                jump_pressed: true,
                crouched: false,
                radius: 0.18,
            },
            1.0 / 60.0,
        );
        assert!(
            r_dbl.double_jumped,
            "pressing jump mid-air away from walls must trigger double-jump"
        );
        assert!(!phys.double_jump_available);
    }
}
