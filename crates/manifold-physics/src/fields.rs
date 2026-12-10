//! Portal-aware 3D physics force fields: gravity zones, Archimedes water buoyancy, wind tunnels, vortex attractors, and jump pads.

use manifold_core::topo::{pass_sight, unfold};
use manifold_core::world::{CellId, ForceFieldDef, ForceFieldKind, World};
use serde::{Deserialize, Serialize};

/// Active runtime 3D force field inside a [`crate::PhysicsWorld`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ForceField {
    pub id: String,
    pub kind: ForceFieldKind,
    pub cell: CellId,
    pub pos: [f32; 3],
    pub radius: f32,
    pub height: f32,
    pub strength: f32,
    pub direction: [f32; 3],
    pub enabled: bool,
    /// Per-field anti-retrigger cooldown for player jump pads (set and counted down by
    /// [`crate::PhysicsWorld::sample_player_environment`]). It belongs to the player being
    /// sampled: with local guests, `manifold-gameplay` swaps each guest's own cooldowns in for
    /// its turn, so this holds player 0's between turns.
    #[serde(default)]
    pub player_cooldown: f32,
}

impl ForceField {
    pub fn from_def(def: &ForceFieldDef) -> Self {
        Self {
            id: def.id.clone(),
            kind: def.kind,
            cell: def.cell,
            pos: def.pos,
            radius: def.radius.max(0.15),
            height: def.height.max(0.15),
            strength: def.strength,
            direction: def.direction,
            enabled: true,
            player_cooldown: 0.0,
        }
    }
}

/// Aggregated force-field effects sampled at a 3D point inside a specific cell chart.
#[derive(Clone, Debug, PartialEq)]
pub struct FieldSample {
    /// Net gravity multiplier (`1.0` = Earth normal, `0.25` = lunar low-G, `0.0` = zero-G, `-0.5` = inverted).
    pub gravity_scale: f32,
    /// Continuous external acceleration `[ax, ay, az]` in cell units/sec^2 (wind, vortex, currents).
    pub accel: [f32; 3],
    /// Fractional submersion `[0.0..=1.0]` inside a `WaterBuoyancy` volume.
    pub water_submersion: f32,
    /// Surface Z elevation of the active water volume (if submerged).
    pub water_surface_z: f32,
    /// Instantaneous launch velocity `[vx, vy, vz]` if touching an active `JumpPad`.
    pub jump_pad_launch: Option<(String, [f32; 3])>,
    /// True if inside a non-standard gravity zone (`gravity_scale != 1.0`).
    pub in_gravity_zone: bool,
}

impl Default for FieldSample {
    fn default() -> Self {
        Self {
            gravity_scale: 1.0,
            accel: [0.0; 3],
            water_submersion: 0.0,
            water_surface_z: 0.0,
            jump_pad_launch: None,
            in_gravity_zone: false,
        }
    }
}

/// Sample all active force fields around `(cell, pos_xyz)` through up to 2 portal hops!
pub fn sample_fields_at(
    world: &World,
    fields: &[ForceField],
    cell: CellId,
    pos_xyz: [f32; 3],
    body_height: f32,
    for_player: bool,
) -> FieldSample {
    let mut out = FieldSample::default();
    if fields.is_empty() || (cell as usize) >= world.len() {
        return out;
    }

    let unfolded = unfold(world, cell, 2, 24, pass_sight);
    let h = body_height.max(0.12);
    let body_mid_z = pos_xyz[2] + h * 0.5;

    for field in fields {
        if !field.enabled {
            continue;
        }
        let Some(u) = unfolded.iter().find(|u| u.cell == field.cell) else {
            continue;
        };
        // Transform field origin & direction into the target body's local cell chart (`cell`).
        let f_xy = u.to_root.point([field.pos[0], field.pos[1]]);
        let f_z = field.pos[2] + u.to_root.dz;
        let dx = pos_xyz[0] - f_xy[0];
        let dy = pos_xyz[1] - f_xy[1];
        let r_xy_sq = dx * dx + dy * dy;
        let max_r = field.radius;
        if r_xy_sq > max_r * max_r {
            continue;
        }
        let z_min = f_z - 0.12;
        let z_max = f_z + field.height;
        if pos_xyz[2] + h < z_min || pos_xyz[2] > z_max {
            continue;
        }

        let r_xy = r_xy_sq.sqrt();
        let radial_falloff = (1.0 - (r_xy / max_r).clamp(0.0, 1.0) * 0.45).clamp(0.2, 1.0);
        let dir_xy = u.to_root.dir([field.direction[0], field.direction[1]]);
        let raw_dir = [dir_xy[0], dir_xy[1], field.direction[2]];
        let d_len =
            (raw_dir[0] * raw_dir[0] + raw_dir[1] * raw_dir[1] + raw_dir[2] * raw_dir[2]).sqrt();
        let unit_dir = if d_len > 1e-4 {
            [raw_dir[0] / d_len, raw_dir[1] / d_len, raw_dir[2] / d_len]
        } else {
            [0.0, 0.0, 1.0]
        };

        match field.kind {
            ForceFieldKind::GravityZone => {
                out.gravity_scale = field.strength;
                out.in_gravity_zone = true;
            }
            ForceFieldKind::WaterBuoyancy => {
                let surface_z = f_z + field.height;
                let depth = (surface_z - pos_xyz[2]).max(0.0);
                let sub = (depth / h).clamp(0.0, 1.0);
                if sub > out.water_submersion {
                    out.water_submersion = sub;
                    out.water_surface_z = surface_z;
                }
                // Optional gentle water current from `direction`
                if d_len > 0.1 {
                    let cur = field.strength.abs().min(2.5) * 0.25 * sub;
                    out.accel[0] += unit_dir[0] * cur;
                    out.accel[1] += unit_dir[1] * cur;
                }
            }
            ForceFieldKind::WindTunnel => {
                let s = field.strength * radial_falloff;
                out.accel[0] += unit_dir[0] * s;
                out.accel[1] += unit_dir[1] * s;
                out.accel[2] += unit_dir[2] * s;
            }
            ForceFieldKind::VortexAttractor => {
                let target_z = f_z + field.height * 0.45;
                let vx = f_xy[0] - pos_xyz[0];
                let vy = f_xy[1] - pos_xyz[1];
                let vz = target_z - body_mid_z;
                let dist = (vx * vx + vy * vy + vz * vz).sqrt().max(0.15);
                let pull =
                    field.strength * (1.0 - (dist / (max_r + field.height)).clamp(0.0, 0.85));
                out.accel[0] += (vx / dist) * pull;
                out.accel[1] += (vy / dist) * pull;
                out.accel[2] += (vz / dist) * pull;
                // Gentle tangential swirl around Z
                let swirl = pull * 0.35;
                out.accel[0] += (-vy / dist) * swirl;
                out.accel[1] += (vx / dist) * swirl;
            }
            ForceFieldKind::JumpPad => {
                if for_player && field.player_cooldown > 0.0 {
                    continue;
                }
                if pos_xyz[2] <= f_z + field.height.min(0.45) {
                    let s = field.strength.max(1.5);
                    out.jump_pad_launch = Some((
                        field.id.clone(),
                        [unit_dir[0] * s, unit_dir[1] * s, unit_dir[2] * s],
                    ));
                }
            }
        }
    }

    out
}
