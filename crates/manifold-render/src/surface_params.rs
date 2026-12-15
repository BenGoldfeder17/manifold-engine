//! Per-slot surface parameters for `CustomPbrSlots`:
//! - `params[k].y`: normal-map convention (`0.0` = DirectX `-Y`, the default and engine's own bakes;
//!   `1.0` = OpenGL `+Y`).
//! - `params[k].z`: image upright orientation (`0.0` = legacy layout, `1.0` = upright rows top-down /
//!   columns left-to-right from the surface front).
//! - `params2[k]`: secondary per-slot parameters: `[world_uv_scale, macro_strength, 0, 0]` for
//!   enabled slots with `world_uv = true`, `[0; 4]` otherwise.

use manifold_assets::{AssetRegistry, NormalConvention};

/// `CustomPbrSlots::params[k].yz` for each material id `0..256`:
/// `[normal_convention (0 = DirectX, 1 = OpenGL), image_upright (0 = legacy, 1 = upright)]`.
pub(crate) fn params_yz(assets: &AssetRegistry) -> [[f32; 2]; 256] {
    let mut out = [[0.0f32; 2]; 256];
    for (dst, layout) in out.iter_mut().zip(&assets.custom_pbr_layout) {
        dst[0] = if layout.normal_convention == NormalConvention::OpenGl { 1.0 } else { 0.0 };
        dst[1] = if layout.image_upright { 1.0 } else { 0.0 };
    }
    out
}

/// Secondary per-slot parameters `params2` per material override: `[world_uv_scale, macro_strength,
/// 0.0, 0.0]` for enabled slots with `world_uv = true`, and `[0.0; 4]` for all other slots.
pub(crate) fn params2(assets: &AssetRegistry) -> [[f32; 4]; 256] {
    let mut out = [[0.0f32; 4]; 256];
    for k in 0..256 {
        if assets.custom_pbr_slots[k] == u32::MAX {
            continue;
        }
        let layout = assets.custom_pbr_layout[k];
        if !layout.world_uv {
            continue;
        }
        let s = manifold_assets::starter::checked_slot_scale(assets.custom_pbr_scale[k], true).unwrap_or(1.0);
        let m = manifold_assets::starter::checked_macro_strength(layout.macro_strength).unwrap_or(0.0);
        out[k] = [s, m, 0.0, 0.0];
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use manifold_assets::SurfaceLayout;

    #[test]
    fn params_yz_follow_the_layout() {
        assert_eq!(params_yz(&AssetRegistry::empty()), [[0.0; 2]; 256]);

        let mut reg = AssetRegistry::empty();
        let mut l5 = SurfaceLayout::default();
        l5.normal_convention = NormalConvention::OpenGl;
        l5.image_upright = true;
        reg.custom_pbr_layout[5] = l5;

        let mut l6 = SurfaceLayout::default();
        l6.normal_convention = NormalConvention::DirectX;
        l6.image_upright = true;
        reg.custom_pbr_layout[6] = l6;

        let yz = params_yz(&reg);
        assert_eq!(yz[5], [1.0, 1.0]);
        assert_eq!(yz[6], [0.0, 1.0]);
        assert_eq!(yz[0], [0.0, 0.0]);
        assert_eq!(yz[7], [0.0, 0.0]);
    }

    #[test]
    fn params2_follow_the_layout() {
        assert_eq!(params2(&AssetRegistry::empty()), [[0.0; 4]; 256]);

        let mut reg = AssetRegistry::empty();
        // Enabled world-UV slot -> [4.0, 0.5, 0.0, 0.0].
        reg.custom_pbr_slots[3] = 0;
        reg.custom_pbr_scale[3] = 4.0;
        reg.custom_pbr_layout[3].world_uv = true;
        reg.custom_pbr_layout[3].macro_strength = 0.5;

        // Enabled non-world slot (even with macro_strength set) -> zeros.
        reg.custom_pbr_slots[4] = 3;
        reg.custom_pbr_scale[4] = 0.5;
        reg.custom_pbr_layout[4].world_uv = false;
        reg.custom_pbr_layout[4].macro_strength = 0.7;

        // Disabled slot (even with world_uv set) -> zeros.
        reg.custom_pbr_slots[5] = u32::MAX;
        reg.custom_pbr_scale[5] = 4.0;
        reg.custom_pbr_layout[5].world_uv = true;
        reg.custom_pbr_layout[5].macro_strength = 0.5;

        let p2 = params2(&reg);
        assert_eq!(p2[3], [4.0, 0.5, 0.0, 0.0]);
        assert_eq!(p2[4], [0.0, 0.0, 0.0, 0.0]);
        assert_eq!(p2[5], [0.0, 0.0, 0.0, 0.0]);
        assert_eq!(p2[0], [0.0, 0.0, 0.0, 0.0]);
    }
}
