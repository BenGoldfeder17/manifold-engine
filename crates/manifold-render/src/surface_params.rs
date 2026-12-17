//! Per-slot surface parameters for `CustomPbrSlots`:
//! - `params[k].y`: normal-map convention (`0.0` = DirectX `-Y`, the default and engine's own bakes;
//!   `1.0` = OpenGL `+Y`).
//! - `params[k].z`: image upright orientation (`0.0` = legacy layout, `1.0` = upright rows top-down /
//!   columns left-to-right from the surface front).
//! - `params[k].w` and `params2[k].w`: image drift along the surface's `u` and `v` in image
//!   repeats per second (`scroll / scale`), for every enabled slot ([`scroll_rates`]).
//! - `params2[k]`: secondary per-slot parameters: `[world_uv_scale, macro, anti_tiling, scroll_v]`
//!   for enabled slots with `world_uv = true`, `[0, 0, 0, scroll_v]` otherwise. `macro` packs two
//!   values ([`pack_macro`]): its fractional part and `1.0` are the macro strength, and twice the
//!   8-bit macro hue is added on top, so a slot without hue holds the strength unchanged.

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

/// `params2[k].y`: macro strength (`0..=1`) plus `2 * round(hue * 255)`. With `hue = 0` this is
/// the strength bit for bit; [`unpack_macro`] and `slot_macro` in `light_surface.wgsl` take it
/// apart again (the hue comes back quantised to 8 bits).
pub(crate) fn pack_macro(strength: f32, hue: f32) -> f32 {
    strength.clamp(0.0, 1.0) + 2.0 * (hue.clamp(0.0, 1.0) * 255.0).round()
}

/// `(strength, hue)` of a [`pack_macro`] value.
pub(crate) fn unpack_macro(packed: f32) -> (f32, f32) {
    let q = (packed * 0.5).floor();
    (packed - 2.0 * q, q / 255.0)
}

/// Image drift of every enabled slot in image repeats per second along the surface's `u` and `v`
/// (`SurfaceLayout::scroll` in cells per second over the image size in cells); `[0, 0]` for slots
/// without an override or without scroll. `[k][0]` is uploaded as `params[k].w`, `[k][1]` as
/// `params2[k].w`.
pub(crate) fn scroll_rates(assets: &AssetRegistry) -> [[f32; 2]; 256] {
    let mut out = [[0.0f32; 2]; 256];
    for k in 0..256 {
        if assets.custom_pbr_slots[k] == u32::MAX {
            continue;
        }
        let layout = assets.custom_pbr_layout[k];
        let Ok(scroll) = manifold_assets::checked_scroll(layout.scroll) else { continue };
        if scroll == [0.0, 0.0] {
            continue;
        }
        let s = manifold_assets::starter::checked_slot_scale(assets.custom_pbr_scale[k], layout.world_uv)
            .unwrap_or(1.0)
            .max(1.0e-3);
        out[k] = [scroll[0] / s, scroll[1] / s];
    }
    out
}

/// Secondary per-slot parameters `params2` per material override: `[world_uv_scale, macro
/// ([`pack_macro`]), anti_tiling, scroll_v rate]` for enabled slots with `world_uv = true`, and
/// `[0, 0, 0, scroll_v rate]` for all other slots (`[0.0; 4]` unless the slot scrolls).
pub(crate) fn params2(assets: &AssetRegistry) -> [[f32; 4]; 256] {
    let mut out = [[0.0f32; 4]; 256];
    let rates = scroll_rates(assets);
    for k in 0..256 {
        if assets.custom_pbr_slots[k] == u32::MAX {
            continue;
        }
        out[k][3] = rates[k][1];
        let layout = assets.custom_pbr_layout[k];
        if !layout.world_uv {
            continue;
        }
        let s = manifold_assets::starter::checked_slot_scale(assets.custom_pbr_scale[k], true).unwrap_or(1.0);
        let m = manifold_assets::starter::checked_macro_strength(layout.macro_strength).unwrap_or(0.0);
        let hue = manifold_assets::checked_macro_hue(layout.macro_hue).unwrap_or(0.0);
        let anti = manifold_assets::checked_anti_tiling(layout.anti_tiling).unwrap_or(0.0);
        out[k] = [s, pack_macro(m, hue), anti, rates[k][1]];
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

    /// Issue #130: stochastic tiling, image drift and macro hue ride in the formerly reserved
    /// floats; slots that use none of them upload exactly what they did before.
    #[test]
    fn anti_tiling_scroll_and_hue_fill_the_reserved_floats() {
        let mut reg = AssetRegistry::empty();
        // World-UV slot with everything on: image 4 cells wide drifting 2 cells/s east, 1 south.
        reg.custom_pbr_slots[3] = 0;
        reg.custom_pbr_scale[3] = 4.0;
        reg.custom_pbr_layout[3].world_uv = true;
        reg.custom_pbr_layout[3].macro_strength = 0.5;
        reg.custom_pbr_layout[3].macro_hue = 1.0;
        reg.custom_pbr_layout[3].anti_tiling = 0.75;
        reg.custom_pbr_layout[3].scroll = [2.0, -1.0];
        // Cell-local slot (two images per cell): only the drift applies.
        reg.custom_pbr_slots[4] = 3;
        reg.custom_pbr_scale[4] = 0.5;
        reg.custom_pbr_layout[4].macro_hue = 0.5;
        reg.custom_pbr_layout[4].anti_tiling = 0.5;
        reg.custom_pbr_layout[4].scroll = [0.25, 0.0];
        // No override: nothing, whatever the layout says.
        reg.custom_pbr_layout[5].world_uv = true;
        reg.custom_pbr_layout[5].scroll = [1.0, 1.0];
        reg.custom_pbr_layout[5].anti_tiling = 1.0;

        let p2 = params2(&reg);
        assert_eq!(p2[3], [4.0, 0.5 + 510.0, 0.75, -0.25]);
        assert_eq!(p2[4], [0.0, 0.0, 0.0, 0.0]);
        assert_eq!(p2[5], [0.0; 4]);
        let rates = scroll_rates(&reg);
        assert_eq!((rates[3], rates[4], rates[5]), ([0.5, -0.25], [0.5, 0.0], [0.0, 0.0]));

        // The packed macro value comes apart again; without hue it is the strength bit for bit.
        for strength in [0.0f32, 0.1, 0.5, 0.999_999, 1.0] {
            assert_eq!(pack_macro(strength, 0.0).to_bits(), strength.to_bits());
            assert_eq!(unpack_macro(pack_macro(strength, 0.0)), (strength, 0.0));
            for hue in [1.0f32 / 255.0, 0.2, 0.5, 1.0] {
                let (s, h) = unpack_macro(pack_macro(strength, hue));
                assert!((s - strength).abs() < 1.0e-4, "strength {strength} hue {hue}: {s}");
                assert!((h - hue).abs() <= 0.5 / 255.0 + 1.0e-6, "strength {strength} hue {hue}: {h}");
            }
        }
    }
}
