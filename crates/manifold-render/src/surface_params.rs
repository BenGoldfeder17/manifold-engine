//! Per-slot surface parameters for `CustomPbrSlots` (stage-0 zero stubs; filled by R18a/R18b).

#![allow(dead_code)] // stage-0 stub: R3b1b calls these and R18a/R18b fill them

use manifold_assets::AssetRegistry;

/// Reserved `params.yz` slots per material override (zero at stage 0; filled by R18a).
pub(crate) fn params_yz(_assets: &AssetRegistry) -> [[f32; 2]; 256] {
    [[0.0; 2]; 256]
}

/// Secondary per-slot parameters `params2` per material override (zero at stage 0; filled by R18b).
pub(crate) fn params2(_assets: &AssetRegistry) -> [[f32; 4]; 256] {
    [[0.0; 4]; 256]
}
