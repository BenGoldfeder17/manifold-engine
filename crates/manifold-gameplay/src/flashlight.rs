//! The players' flashlight: its settings ([`GameSession::flashlight`]) and where it sits
//! ([`FlashlightMode`]).
//!
//! - **Headlamp** (the default): the renderer's analytic spot at the eye
//!   ([`manifold_render::FlashlightState`], from [`GameSession::flashlight_state_for`]). It
//!   casts no shadows; none would be seen from the eye anyway.
//! - **Handheld**: a real spot light a little away from the eye, in
//!   [`GameSession::build_dynamic_lights`]. Physical shading shadows it like any dynamic light,
//!   so walls, props and actors throw shadows; view models (held tools) never do, since every
//!   shadow ray passes through them.
//! - In a built-in third-person view the flashlight is always a spot light at the character
//!   (the headlamp would light the character's back), whatever the mode.
//!
//! Both kinds take their colour, cone and reach from [`GameSession::flashlight`], their strength
//! in physical shading from its `candela` and in stylised shading from its `intensity`.

use crate::GameSession;
use manifold_core::follow::walk_segment;
use manifold_render::{DynamicLightInput, LightUnits};

/// Where the first-person flashlight sits ([`GameSession::flashlight_mode`]).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum FlashlightMode {
    /// At the eye, as the camera headlamp: unshadowed, lights only that player's own view.
    #[default]
    Headlamp,
    /// A spot light held away from the eye, at `forward` cells along the view, `right` toward
    /// the right edge of the screen and `up` toward its top (a hand-held torch is about
    /// `Handheld { forward: 0.2, right: 0.1, up: -0.1 }`). It is a dynamic light: seen in every
    /// view, shadowed in physical shading, and stopped by walls on its way from the eye.
    Handheld { forward: f32, right: f32, up: f32 },
}

/// How far ahead of the eye the third-person flashlight sits (cells).
const CHARACTER_SPOT_AHEAD: f32 = 0.15;
/// Clearance the spot keeps from a wall it is pushed against (cells).
const SPOT_CLEARANCE: f32 = 0.02;

impl GameSession {
    /// The spot light of player `i`'s flashlight, when it is one this frame: in a built-in
    /// third-person view, or in first person with [`FlashlightMode::Handheld`]. `None` when the
    /// flashlight is off or is the camera headlamp.
    pub(crate) fn flashlight_spot(&self, i: usize) -> Option<DynamicLightInput> {
        if !self.player(i).flashlight_on {
            return None;
        }
        let aim = self.aim_camera(i);
        let (f, r, u) = aim.basis();
        let offset = if self.third_person_active(i) {
            [0, 1, 2].map(|k| f[k] * CHARACTER_SPOT_AHEAD)
        } else {
            match self.flashlight_mode {
                FlashlightMode::Headlamp => return None,
                FlashlightMode::Handheld { forward, right, up } => {
                    [0, 1, 2].map(|k| f[k] * forward + r[k] * right + u[k] * up)
                }
            }
        };
        let len = (offset[0] * offset[0] + offset[1] * offset[1] + offset[2] * offset[2]).sqrt();
        let (cell, pos, dir) = if len.is_finite() && len > 1.0e-5 {
            let end = walk_segment(&self.world, aim.cell, aim.pos, offset, len, SPOT_CLEARANCE)?;
            (end.cell, end.pos, end.xf.dir3(f))
        } else if len == 0.0 {
            (aim.cell, aim.pos, f)
        } else {
            return None;
        };
        let lamp = self.flashlight;
        Some(DynamicLightInput {
            cell,
            pos,
            color: lamp.color,
            intensity: lamp.candela,
            units: LightUnits::Candela,
            stylised_intensity: lamp.intensity,
            radius: lamp.range,
            spot_dir: dir,
            spot_cos: lamp.spot_cos,
            ..DynamicLightInput::default()
        })
    }
}
