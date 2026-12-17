//! Per-instance tint and opacity of a mesh placement, packed into `GpuMeshInst::extra[0]`
//! (`inst_extra.x` in `march.wgsl`).
//!
//! Word layout: `0` = no tint, fully opaque (so a zeroed instance draws as it always did).
//! Otherwise bits 0-23 are the tint's red, green and blue as `multiplier * 127` (0..=255, so `1.0`
//! is exactly 127 and the range is `0.0..=2.0`), and bits 24-31 the opacity as unorm8 (never 0).

use crate::bvh::GpuMeshInst;

/// Tint byte of a multiplier of exactly `1.0`.
pub const INST_TINT_UNIT: u32 = 127;
/// Largest tint multiplier (`255 / 127`).
pub const INST_TINT_MAX: f32 = 255.0 / 127.0;
/// Opacity at and above which shadow, reflection, GI and probe rays (and the CPU tracers) treat
/// an instance as solid; below it they pass through. Camera rays cut it out stochastically instead.
pub const INST_OPACITY_SOLID: f32 = 0.5;

/// `tint` with every non-finite or negative component replaced by `1.0` (the neutral multiplier)
/// and clamped to [`INST_TINT_MAX`].
pub fn sanitize_tint(tint: [f32; 3]) -> [f32; 3] {
    tint.map(|c| if c.is_finite() && c >= 0.0 { c.min(INST_TINT_MAX) } else { 1.0 })
}

/// `opacity` clamped to `0..=1`; a non-finite value is `1.0` (opaque).
pub fn sanitize_opacity(opacity: f32) -> f32 {
    if opacity.is_finite() { opacity.clamp(0.0, 1.0) } else { 1.0 }
}

/// Pack a tint and an opacity into the instance word. A neutral tint (`[1.0; 3]`) at full opacity
/// is `0`. An opacity above zero never packs to an opacity byte of zero.
pub fn pack_inst_tint(tint: [f32; 3], opacity: f32) -> u32 {
    let t = sanitize_tint(tint).map(|c| ((c * INST_TINT_UNIT as f32).round() as u32).min(255));
    let a = ((sanitize_opacity(opacity) * 255.0).round() as u32).clamp(1, 255);
    if t == [INST_TINT_UNIT; 3] && a == 255 {
        return 0;
    }
    t[0] | (t[1] << 8) | (t[2] << 16) | (a << 24)
}

/// Tint multiplier and opacity of an instance word (`([1.0; 3], 1.0)` for `0`).
pub fn unpack_inst_tint(word: u32) -> ([f32; 3], f32) {
    if word == 0 {
        return ([1.0; 3], 1.0);
    }
    let c = |shift: u32| ((word >> shift) & 0xFF) as f32 / INST_TINT_UNIT as f32;
    ([c(0), c(8), c(16)], (word >> 24) as f32 / 255.0)
}

/// Tint multiplier of `inst` (`mesh_inst_tint` in `march.wgsl`).
pub fn inst_tint(inst: &GpuMeshInst) -> [f32; 3] {
    unpack_inst_tint(inst.extra[0]).0
}

/// Opacity of `inst` (`mesh_inst_opacity` in `march.wgsl`).
pub fn inst_opacity(inst: &GpuMeshInst) -> f32 {
    unpack_inst_tint(inst.extra[0]).1
}

/// Whether the CPU tracers, and the GPU's shadow, reflection, GI and probe rays, test `inst` at
/// all: its opacity is above [`INST_OPACITY_SOLID`] (or exactly at it, after packing).
pub fn inst_is_solid(inst: &GpuMeshInst) -> bool {
    inst_opacity(inst) > INST_OPACITY_SOLID
}

/// A triangle's sRGB-encoded base colour `rgb` with `inst`'s tint multiplied in, clamped to `0..=1`.
/// This is what the shaders draw for a triangle without a base-colour texture. For a triangle with
/// one, the shaders multiply the colour, the tint and the texel first and clamp the product (so
/// colour 0.8, tint 2 and texel 0.5 give 0.8, where clamping before the texel gives 0.5). A reader
/// with a base-colour texture must therefore not multiply the texel by this function's clamped
/// result; the reference integrator clamps after the texture.
pub fn tinted_rgb(inst: &GpuMeshInst, rgb: [f32; 3]) -> [f32; 3] {
    if inst.extra[0] == 0 {
        return rgb;
    }
    let t = inst_tint(inst);
    [0, 1, 2].map(|k| (rgb[k] * t[k]).clamp(0.0, 1.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neutral_packs_to_zero_and_round_trips() {
        assert_eq!(pack_inst_tint([1.0; 3], 1.0), 0);
        assert_eq!(unpack_inst_tint(0), ([1.0; 3], 1.0));
        // Bad input is neutral, not black or invisible.
        assert_eq!(pack_inst_tint([f32::NAN, -1.0, f32::INFINITY], f32::NAN), 0);
        let w = pack_inst_tint([2.0, 0.5, 0.0], 0.25);
        let (t, a) = unpack_inst_tint(w);
        assert!((t[0] - 2.0).abs() < 0.01 && (t[1] - 0.5).abs() < 0.01 && t[2] == 0.0, "{t:?}");
        assert!((a - 0.25).abs() < 0.004);
        // A white tint at reduced opacity keeps an exact multiplier of 1.
        assert_eq!(unpack_inst_tint(pack_inst_tint([1.0; 3], 0.5)).0, [1.0; 3]);
        // The smallest opacity still packs to a non-zero word; black at full opacity too.
        assert_ne!(pack_inst_tint([1.0; 3], 1.0e-6) >> 24, 0);
        assert_ne!(pack_inst_tint([0.0; 3], 1.0), 0);
        assert_eq!(unpack_inst_tint(pack_inst_tint([9.0; 3], 1.0)).0, [INST_TINT_MAX; 3]);
    }

    #[test]
    fn half_opacity_is_solid_for_fixed_rule_rays() {
        let mut inst = <GpuMeshInst as bytemuck::Zeroable>::zeroed();
        assert!(inst_is_solid(&inst));
        inst.extra[0] = pack_inst_tint([1.0; 3], 0.5);
        assert!(inst_is_solid(&inst));
        inst.extra[0] = pack_inst_tint([1.0; 3], 0.49);
        assert!(!inst_is_solid(&inst));
        inst.extra[0] = pack_inst_tint([1.0, 0.5, 0.25], 1.0);
        assert_eq!(tinted_rgb(&inst, [0.8, 0.8, 0.8])[0], 0.8);
        assert!((tinted_rgb(&inst, [0.8, 0.8, 0.8])[1] - 0.8 * 64.0 / 127.0).abs() < 1.0e-6);
    }
}
