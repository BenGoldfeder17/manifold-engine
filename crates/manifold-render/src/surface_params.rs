//! Per-slot surface parameters for `CustomPbrSlots`:
//! - `params[k].y`: normal-map convention (`0.0` = DirectX `-Y`, the default and engine's own bakes;
//!   `1.0` = OpenGL `+Y`).
//! - `params[k].z`: image upright orientation (`0.0` = legacy layout, `1.0` = upright rows top-down /
//!   columns left-to-right from the surface front).
//! - `params2[k]`: secondary per-slot parameters (world UV scale and macro strength; filled by R19b).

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

/// Secondary per-slot parameters `params2` per material override (zero until R19b).
pub(crate) fn params2(_assets: &AssetRegistry) -> [[f32; 4]; 256] {
    [[0.0; 4]; 256]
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
}
