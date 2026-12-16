//! Portal-aware 3D physics constraints & joints (distance ropes, Hooke springs, linear slider rails, and motor spinners).

use crate::rigid::{BodyId, RigidBody};
use manifold_core::topo::{pass_link, pass_sight, unfold};
use manifold_core::world::{CellId, ConstraintKind, World};
use serde::{Deserialize, Serialize};

pub type ConstraintId = u32;

/// Active runtime physics constraint connecting a dynamic rigid body to a world anchor or second body across portals.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PhysicsConstraint {
    pub id: ConstraintId,
    pub name: String,
    pub kind: ConstraintKind,
    pub body_a: BodyId,
    pub body_b: Option<BodyId>,
    pub anchor_cell: CellId,
    pub anchor_pos: [f32; 3],
    pub rest_length: f32,
    pub stiffness: f32,
    pub damping: f32,
    /// Tension threshold above which the constraint snaps (`0.0` = unbreakable).
    pub break_force: f32,
    pub axis: [f32; 3],
    #[serde(default)]
    pub broken: bool,
    #[serde(default)]
    pub last_tension: f32,
}

impl PhysicsConstraint {
    pub fn distance_rope(
        name: impl Into<String>,
        body_a: BodyId,
        anchor_cell: CellId,
        anchor_pos: [f32; 3],
        rest_length: f32,
    ) -> Self {
        Self {
            id: 0,
            name: name.into(),
            kind: ConstraintKind::DistanceRope,
            body_a,
            body_b: None,
            anchor_cell,
            anchor_pos,
            rest_length: rest_length.max(0.05),
            stiffness: 0.92,
            damping: 0.35,
            break_force: 0.0,
            axis: [0.0, 0.0, 1.0],
            broken: false,
            last_tension: 0.0,
        }
    }

    pub fn spring_damper(
        name: impl Into<String>,
        body_a: BodyId,
        anchor_cell: CellId,
        anchor_pos: [f32; 3],
        rest_length: f32,
        stiffness: f32,
        damping: f32,
    ) -> Self {
        Self {
            id: 0,
            name: name.into(),
            kind: ConstraintKind::SpringDamper,
            body_a,
            body_b: None,
            anchor_cell,
            anchor_pos,
            rest_length: rest_length.max(0.0),
            stiffness: stiffness.max(0.5),
            damping: damping.max(0.0),
            break_force: 0.0,
            axis: [0.0, 0.0, 1.0],
            broken: false,
            last_tension: 0.0,
        }
    }

    pub fn slider_rail(
        name: impl Into<String>,
        body_a: BodyId,
        anchor_cell: CellId,
        anchor_pos: [f32; 3],
        axis: [f32; 3],
        half_travel: f32,
    ) -> Self {
        Self {
            id: 0,
            name: name.into(),
            kind: ConstraintKind::SliderRail,
            body_a,
            body_b: None,
            anchor_cell,
            anchor_pos,
            rest_length: half_travel.max(0.05),
            stiffness: 0.95,
            damping: 0.25,
            break_force: 0.0,
            axis,
            broken: false,
            last_tension: 0.0,
        }
    }

    pub fn motor_spinner(name: impl Into<String>, body_a: BodyId, target_rad_per_sec: f32) -> Self {
        Self {
            id: 0,
            name: name.into(),
            kind: ConstraintKind::MotorSpinner,
            body_a,
            body_b: None,
            anchor_cell: 0,
            anchor_pos: [0.5, 0.5, 0.5],
            rest_length: 0.0,
            stiffness: target_rad_per_sec,
            damping: 6.0,
            break_force: 0.0,
            axis: [0.0, 0.0, 1.0],
            broken: false,
            last_tension: 0.0,
        }
    }
}

/// Solve all active constraints for one timestep across portals; returns `(id, name)` of any constraints that snapped.
pub fn solve_constraints(
    world: &World,
    bodies: &mut [RigidBody],
    constraints: &mut [PhysicsConstraint],
    dt: f32,
) -> Vec<(ConstraintId, String)> {
    let mut newly_broken = Vec::new();
    if !dt.is_finite() || dt <= 1e-6 || constraints.is_empty() || world.is_empty() {
        return newly_broken;
    }

    for c in constraints.iter_mut() {
        if c.broken {
            continue;
        }
        let Some(idx_a) = bodies.iter().position(|b| b.id == c.body_a) else {
            continue;
        };

        // MotorSpinner operates purely on body_a's yaw angular velocity
        if c.kind == ConstraintKind::MotorSpinner {
            let b = &mut bodies[idx_a];
            let target = if b.pose.mirror { -c.stiffness } else { c.stiffness };
            let blend = (c.damping.max(1.0) * dt).clamp(0.0, 1.0);
            b.ang_vel_yaw += (target - b.ang_vel_yaw) * blend;
            b.wake();
            continue;
        }

        let cell_a = bodies[idx_a].pose.cell;
        if (cell_a as usize) >= world.len() {
            continue;
        }
        let pos_a = bodies[idx_a].center_xyz();
        let vel_a = bodies[idx_a].vel;
        let inv_m_a = bodies[idx_a].inv_mass();

        // Determine target B (either a second rigid body or a fixed world anchor), unfolded into cell_a's chart!
        let idx_b = c.body_b.and_then(|bid| bodies.iter().position(|b| b.id == bid));
        if idx_b == Some(idx_a) {
            continue;
        }
        let (target_cell, target_pos_local_to_b, vel_b_raw, inv_m_b) = if let Some(ib) = idx_b {
            (bodies[ib].pose.cell, bodies[ib].center_xyz(), bodies[ib].vel, bodies[ib].inv_mass())
        } else {
            (c.anchor_cell, c.anchor_pos, [0.0; 3], 0.0)
        };

        let inv_sum = inv_m_a + inv_m_b;
        if inv_sum <= 1e-6 || (target_cell as usize) >= world.len() {
            continue;
        }

        // Find the target in body A's chart: first through open space, then (rope pulled through a
        // closed door, or the body flung far away) along any glued edge. A target that cannot be
        // reached at all breaks the constraint instead of silently pausing it and snapping later.
        let near = unfold(world, cell_a, 3, 32, pass_sight);
        let u = match near.iter().find(|u| u.cell == target_cell) {
            Some(u) => *u,
            None => {
                let far = unfold(world, cell_a, 6, 128, pass_link);
                match far.iter().find(|u| u.cell == target_cell) {
                    Some(u) => *u,
                    None => {
                        c.broken = true;
                        c.last_tension = 0.0;
                        newly_broken.push((c.id, c.name.clone()));
                        continue;
                    }
                }
            }
        };

        let tb_xy = u.to_root.point([target_pos_local_to_b[0], target_pos_local_to_b[1]]);
        let pos_b = [tb_xy[0], tb_xy[1], target_pos_local_to_b[2] + u.to_root.dz];
        let vb_xy = u.to_root.dir([vel_b_raw[0], vel_b_raw[1]]);
        let vel_b = [vb_xy[0], vb_xy[1], vel_b_raw[2]];
        let from_a_to_b = u.to_root.inverse();

        match c.kind {
            ConstraintKind::DistanceRope => {
                let dx = pos_a[0] - pos_b[0];
                let dy = pos_a[1] - pos_b[1];
                let dz = pos_a[2] - pos_b[2];
                let dist = (dx * dx + dy * dy + dz * dz).sqrt();
                if dist > c.rest_length && dist > 1e-5 {
                    let nx = dx / dist;
                    let ny = dy / dist;
                    let nz = dz / dist;
                    let stretch = dist - c.rest_length;
                    let stiffness = c.stiffness.clamp(0.1, 1.0);
                    let corr = stretch * stiffness;

                    let share_a = inv_m_a / inv_sum;
                    let share_b = inv_m_b / inv_sum;

                    // Position projection (XPBD taut tether)
                    if inv_m_a > 0.0 {
                        let a = &mut bodies[idx_a];
                        a.pose.x -= nx * corr * share_a;
                        a.pose.y -= ny * corr * share_a;
                        a.z -= nz * corr * share_a;
                        a.wake();
                    }
                    if let Some(ib) = idx_b
                        && inv_m_b > 0.0
                    {
                        let d_b = from_a_to_b.dir([nx, ny]);
                        let b = &mut bodies[ib];
                        b.pose.x += d_b[0] * corr * share_b;
                        b.pose.y += d_b[1] * corr * share_b;
                        b.z += nz * corr * share_b;
                        b.wake();
                    }

                    // Velocity damping along taut rope axis
                    let rvx = vel_a[0] - vel_b[0];
                    let rvy = vel_a[1] - vel_b[1];
                    let rvz = vel_a[2] - vel_b[2];
                    let vn = rvx * nx + rvy * ny + rvz * nz;
                    let tension = (stretch / dt.max(1e-3)) + vn.max(0.0);
                    c.last_tension = tension;

                    if c.break_force > 0.0 && tension > c.break_force {
                        c.broken = true;
                        newly_broken.push((c.id, c.name.clone()));
                        continue;
                    }

                    if vn > 0.0 {
                        let imp = (vn + stretch * 4.0) * (1.0 - c.damping.clamp(0.0, 0.85) * 0.25);
                        if inv_m_a > 0.0 {
                            let a = &mut bodies[idx_a];
                            a.vel[0] -= nx * imp * share_a;
                            a.vel[1] -= ny * imp * share_a;
                            a.vel[2] -= nz * imp * share_a;
                        }
                        if let Some(ib) = idx_b
                            && inv_m_b > 0.0
                        {
                            let d_b = from_a_to_b.dir([nx, ny]);
                            let b = &mut bodies[ib];
                            b.vel[0] += d_b[0] * imp * share_b;
                            b.vel[1] += d_b[1] * imp * share_b;
                            b.vel[2] += nz * imp * share_b;
                        }
                    }
                } else {
                    c.last_tension = 0.0;
                }
            }
            ConstraintKind::SpringDamper => {
                let dx = pos_a[0] - pos_b[0];
                let dy = pos_a[1] - pos_b[1];
                let dz = pos_a[2] - pos_b[2];
                let dist = (dx * dx + dy * dy + dz * dz).sqrt();
                if dist > 1e-5 {
                    let nx = dx / dist;
                    let ny = dy / dist;
                    let nz = dz / dist;
                    let stretch = dist - c.rest_length;
                    let rvx = vel_a[0] - vel_b[0];
                    let rvy = vel_a[1] - vel_b[1];
                    let rvz = vel_a[2] - vel_b[2];
                    let vn = rvx * nx + rvy * ny + rvz * nz;

                    let imp_spring = c.stiffness * stretch * dt;
                    let damp_factor = -(-c.damping.max(0.0) * dt * inv_sum).exp_m1();
                    let damp_imp = vn * damp_factor / inv_sum;
                    let force = (imp_spring + damp_imp) / dt;
                    c.last_tension = force.abs();
                    if c.break_force > 0.0 && c.last_tension > c.break_force {
                        c.broken = true;
                        newly_broken.push((c.id, c.name.clone()));
                        continue;
                    }

                    let impulse = (imp_spring + damp_imp).clamp(-12.0, 12.0);
                    if inv_m_a > 0.0 {
                        let a = &mut bodies[idx_a];
                        a.vel[0] -= nx * impulse * inv_m_a;
                        a.vel[1] -= ny * impulse * inv_m_a;
                        a.vel[2] -= nz * impulse * inv_m_a;
                        if impulse.abs() > 0.02 {
                            a.wake();
                        }
                    }
                    if let Some(ib) = idx_b
                        && inv_m_b > 0.0
                    {
                        let d_b = from_a_to_b.dir([nx, ny]);
                        let b = &mut bodies[ib];
                        b.vel[0] += d_b[0] * impulse * inv_m_b;
                        b.vel[1] += d_b[1] * impulse * inv_m_b;
                        b.vel[2] += nz * impulse * inv_m_b;
                        if impulse.abs() > 0.02 {
                            b.wake();
                        }
                    }
                }
            }
            ConstraintKind::SliderRail if inv_m_a <= 0.0 => {}
            ConstraintKind::SliderRail => {
                // Transform rail axis into cell_a's chart
                let ax_xy = u.to_root.dir([c.axis[0], c.axis[1]]);
                let raw = [ax_xy[0], ax_xy[1], c.axis[2]];
                let alen = (raw[0] * raw[0] + raw[1] * raw[1] + raw[2] * raw[2]).sqrt();
                let axis = if alen > 1e-4 { [raw[0] / alen, raw[1] / alen, raw[2] / alen] } else { [1.0, 0.0, 0.0] };
                let rel = [pos_a[0] - pos_b[0], pos_a[1] - pos_b[1], pos_a[2] - pos_b[2]];
                let mut proj = rel[0] * axis[0] + rel[1] * axis[1] + rel[2] * axis[2];
                let limit = c.rest_length.max(0.05);
                let hit_stop = proj.abs() > limit;
                proj = proj.clamp(-limit, limit);

                let target_center = [pos_b[0] + axis[0] * proj, pos_b[1] + axis[1] * proj, pos_b[2] + axis[2] * proj];
                let half_h = bodies[idx_a].shape.height() * 0.5;
                let k = c.stiffness.clamp(0.2, 1.0);
                let a = &mut bodies[idx_a];
                a.pose.x += (target_center[0] - pos_a[0]) * k;
                a.pose.y += (target_center[1] - pos_a[1]) * k;
                a.z += (target_center[2] - half_h - a.z) * k;

                // Project velocity onto rail axis
                let v_along = a.vel[0] * axis[0] + a.vel[1] * axis[1] + a.vel[2] * axis[2];
                let damp = (1.0 - c.damping * dt).clamp(0.5, 1.0);
                let final_v = if hit_stop { -v_along * 0.25 } else { v_along * damp };
                a.vel = [axis[0] * final_v, axis[1] * final_v, axis[2] * final_v];
            }
            ConstraintKind::MotorSpinner => {}
        }
    }

    newly_broken
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rigid::ColliderShape;
    use manifold_core::builder::WorldBuilder;
    use manifold_core::consts::mat;
    use manifold_core::world::{LevelMeta, Pose};

    fn single_cell_world() -> (World, CellId) {
        let mut b = WorldBuilder::new();
        let cell = b.euclidean_room(1, 1, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0).at(0, 0);
        let world = b.finish(LevelMeta { spawn: Pose::new(cell, 0.5, 0.5, 0.0), ..LevelMeta::default() });
        (world, cell)
    }

    #[test]
    fn motor_spinner_reverses_target_spin_in_mirrored_chart() {
        let (world, cell) = single_cell_world();
        let plain = RigidBody::dynamic_prop(
            1,
            None,
            Pose::new(cell, 0.5, 0.5, 0.0),
            0.5,
            ColliderShape::Sphere { radius: 0.1 },
            2.0,
            0.2,
        );
        let mut mirrored = plain.clone();
        mirrored.id = 2;
        mirrored.pose.mirror = true;

        let mut bodies = vec![plain, mirrored];
        let mut constraints = vec![
            PhysicsConstraint::motor_spinner("spin_plain", 1, 4.0),
            PhysicsConstraint::motor_spinner("spin_mirrored", 2, 4.0),
        ];

        solve_constraints(&world, &mut bodies, &mut constraints, 0.05);

        assert!(bodies[0].ang_vel_yaw > 0.0, "expected positive spin in plain chart, got {}", bodies[0].ang_vel_yaw);
        assert!(bodies[1].ang_vel_yaw < 0.0, "expected negative spin when mirrored, got {}", bodies[1].ang_vel_yaw);
        assert!((bodies[0].ang_vel_yaw + bodies[1].ang_vel_yaw).abs() < 1e-5);
    }

    #[test]
    fn spring_damper_remains_stable_with_light_mass_and_strong_damping() {
        let (world, cell) = single_cell_world();

        for (dt, strict_positive) in [(0.1f32, false), (0.02f32, true)] {
            let mut body = RigidBody::dynamic_prop(
                1,
                None,
                Pose::new(cell, 0.5, 0.5, 0.0),
                0.9,
                ColliderShape::Sphere { radius: 0.1 },
                0.05,
                0.0,
            );
            body.vel = [0.0, 0.0, 1.0];
            let mut bodies = vec![body];
            let spring = PhysicsConstraint::spring_damper("damper", 1, cell, [0.5, 0.5, 0.0], 1.0, 0.5, 10.0);
            let mut constraints = vec![spring];

            let mut prev = bodies[0].vel[2];
            for step in 0..5 {
                solve_constraints(&world, &mut bodies, &mut constraints, dt);
                let v = bodies[0].vel[2];
                assert!(v.is_finite(), "velocity became non-finite at step {step} (dt={dt})");
                assert!(v >= -1e-5 && v <= prev + 1e-5, "damping reversed or grew velocity (dt={dt}): {prev} -> {v}");
                if strict_positive {
                    assert!(v > 0.0 && v < prev, "expected strict monotonic decay (dt={dt}): {prev} -> {v}");
                }
                prev = v;
            }
            assert!(prev.abs() < 1e-3, "expected velocity to decay near zero (dt={dt}), got {prev}");
        }
    }

    #[test]
    fn solve_constraints_ignores_non_finite_dt() {
        let (world, cell) = single_cell_world();
        let mut body = RigidBody::dynamic_prop(
            1,
            None,
            Pose::new(cell, 0.5, 0.5, 0.0),
            0.9,
            ColliderShape::Sphere { radius: 0.1 },
            1.0,
            0.0,
        );
        body.vel = [0.5, 0.0, 1.0];
        let mut bodies = vec![body.clone()];
        let mut constraints = vec![PhysicsConstraint::motor_spinner("spin", 1, 3.0)];

        let broken = solve_constraints(&world, &mut bodies, &mut constraints, f32::NAN);
        assert!(broken.is_empty());
        assert_eq!(bodies[0], body);
    }
}
