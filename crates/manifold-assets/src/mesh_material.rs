//! The mesh material record (one per glTF material of a resident mesh; filled by R11b).

use crate::bvh::NO_MESH_TEX;
use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuMeshMaterial {
    /// `x` base colour, `y` normal, `z` ORM, `w` emissive: `tex_layer` words (class bits + index),
    /// `NO_MESH_TEX` = none.
    pub layers: [u32; 4],
    /// `rgb` emissive factor x `KHR_materials_emissive_strength` (linear); `a` = normal scale.
    pub emissive: [f32; 4],
    /// `x` roughness factor, `y` metallic factor, `z` occlusion strength, `w` IOR.
    pub params: [f32; 4],
    /// Material feature flags and packed parameters (see `MESH_MAT_*` constants).
    pub flags: [u32; 4],
}

pub const MESH_MATERIAL_COUNT: usize = 1024;
pub const NO_MESH_MATERIAL: u32 = 0;

pub const MESH_MAT_AUTHORED: u32 = 1 << 0;
pub const MESH_MAT_THIN: u32 = 1 << 1;
pub const MESH_MAT_DOUBLE_SIDED: u32 = 1 << 2;
pub const MESH_MAT_TRANSMISSIVE: u32 = 1 << 3;
pub const MESH_MAT_GRAIN_OFF: u32 = 1 << 4;
pub const MESH_MAT_GRAIN_ON: u32 = 1 << 5;
pub const MESH_MAT_NORMAL_GREEN_DOWN: u32 = 1 << 6;
pub const MESH_MAT_SAMPLED_EMITTER: u32 = 1 << 7;
/// 3-bit subsurface class shift in `flags[0]` (bits 8-10).
pub const MESH_MAT_SUBSURFACE_SHIFT: u32 = 8;
pub const MESH_MAT_TRANSLUCENT_FOLIAGE: u32 = 1 << 11;
/// The material's emission is never fitted into an area light ([`MeshMaterial::emits_light`] is
/// `false`). Read on the CPU only, by the emissive-mesh analysis.
pub const MESH_MAT_NO_LIGHT: u32 = 1 << 12;

/// Unorm8 transmission factor shift in `flags[1]` (bits 0-7).
pub const MESH_MAT_TRANSMISSION_SHIFT: u32 = 0;
/// Unorm8 translucency factor shift in `flags[1]` (bits 8-15).
pub const MESH_MAT_TRANSLUCENCY_SHIFT: u32 = 8;
/// Unorm8 alpha cutoff shift in `flags[1]` (bits 16-23).
pub const MESH_MAT_ALPHA_CUTOFF_SHIFT: u32 = 16;

const _: () = assert!(std::mem::size_of::<GpuMeshMaterial>() == 64);

/// One glTF material of an imported mesh, as the importer resolved it. [`crate::PartSurface::material`]
/// names it (1-based; `0` = none).
#[derive(Clone, Debug, PartialEq)]
pub struct MeshMaterial {
    /// glTF material name, or `material<i>` (`i` = glTF material index) when unnamed.
    pub name: String,
    /// Local layer word, as [`crate::gltf_mesh::StaticTri::tex_layer`] (an index into
    /// [`crate::MeshAsset::textures`], or with [`crate::MESH_TEX_LARGE_BIT`] into
    /// [`crate::MeshAsset::large_textures`]); [`NO_MESH_TEX`] = no map.
    pub base_layer: u32,
    pub normal_layer: u32,
    /// `r` occlusion, `g` roughness, `b` metallic, `a` 255 (linear data).
    pub orm_layer: u32,
    /// sRGB colour, `a` 255.
    pub emissive_layer: u32,
    /// Linear `emissiveFactor` x `KHR_materials_emissive_strength` (HDR, not clamped).
    pub emissive: [f32; 3],
    /// `normalTexture.scale` (`1.0` when absent).
    pub normal_scale: f32,
    /// `roughnessFactor` as authored (not quantised).
    pub roughness: f32,
    /// `metallicFactor` as authored (not quantised).
    pub metallic: f32,
    /// `occlusionTexture.strength` (`1.0` when absent).
    pub occlusion_strength: f32,
    /// As [`crate::gltf_mesh::StaticTri::alpha_cutoff`]: `0` opaque, `MASK` its cutoff, `BLEND` `0.5`.
    pub alpha_cutoff: f32,
    pub double_sided: bool,
    /// Opt-in flag for full authored PBR shading in physical mode.
    pub authored: bool,
    /// Procedural micro-grain override on this material.
    pub grain: GrainMode,
    /// Thin-walled or volumetric transmission factor in `0..=1` (`KHR_materials_transmission`).
    pub transmission: f32,
    /// Index of refraction (`KHR_materials_ior`, default `1.5`).
    pub ior: f32,
    /// Volume thickness factor in metres (`KHR_materials_volume`: `<= 0` thin glass, `> 0` solid glass).
    pub thickness: f32,
    /// Beer-Lambert attenuation distance in metres (`KHR_materials_volume`, `f32::INFINITY` = none).
    pub attenuation_distance: f32,
    /// Linear Beer-Lambert attenuation colour (`KHR_materials_volume`, default `[1.0; 3]`).
    pub attenuation_color: [f32; 3],
    /// Back-lit foliage translucency factor in `0..=1`.
    pub translucency: f32,
    /// Subsurface scattering class.
    pub subsurface: SubsurfaceClass,
    /// Green-channel convention of this material's normal map.
    pub normal_convention: MeshNormalConvention,
    /// Opt-in flag promoting this material to an extracted physical area light (`MESH_MAT_SAMPLED_EMITTER`)
    /// even when its emitted luminance is below [`crate::EMISSIVE_MESH_THRESHOLD_NITS`].
    pub sampled_emitter: bool,
    /// The material's glow lights the scene (default `true`). With `false` its triangles are left
    /// out of the area lights fitted from the mesh in physical shading (`MESH_MAT_NO_LIGHT`), and
    /// their emission is dropped on diffuse bounce, rough-reflection and probe hits, so the
    /// material still glows to the camera and in sharp reflections but adds no light. Wins over
    /// `sampled_emitter`.
    pub emits_light: bool,
}

/// Procedural micro-grain policy on a mesh material (`assets.toml` key `grain`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GrainMode {
    /// Engine default (no grain on textured surfaces).
    #[default]
    Auto,
    On,
    Off,
}

/// Green-channel convention of a mesh material's normal map (`assets.toml` key `normal_convention`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum MeshNormalConvention {
    #[default]
    #[serde(rename = "gl", alias = "opengl")]
    OpenGl,
    #[serde(rename = "dx", alias = "directx")]
    DirectX,
}

/// Subsurface scattering class (`assets.toml` key `subsurface`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SubsurfaceClass {
    #[default]
    None,
    Skin,
    Wax,
    Marble,
}

impl Default for MeshMaterial {
    fn default() -> Self {
        Self {
            name: String::new(),
            base_layer: NO_MESH_TEX,
            normal_layer: NO_MESH_TEX,
            orm_layer: NO_MESH_TEX,
            emissive_layer: NO_MESH_TEX,
            emissive: [0.0; 3],
            normal_scale: 1.0,
            roughness: 1.0,
            metallic: 1.0,
            occlusion_strength: 1.0,
            alpha_cutoff: 0.0,
            double_sided: false,
            authored: false,
            grain: GrainMode::Auto,
            transmission: 0.0,
            ior: 1.5,
            thickness: 0.0,
            attenuation_distance: f32::INFINITY,
            attenuation_color: [1.0, 1.0, 1.0],
            translucency: 0.0,
            subsurface: SubsurfaceClass::None,
            normal_convention: MeshNormalConvention::OpenGl,
            sampled_emitter: false,
            emits_light: true,
        }
    }
}

impl MeshMaterial {
    /// `true` when this material carries a normal, ORM, or emissive map.
    pub fn has_maps(&self) -> bool {
        self.normal_layer != NO_MESH_TEX || self.orm_layer != NO_MESH_TEX || self.emissive_layer != NO_MESH_TEX
    }

    /// `true` when this material needs an entry in the registry-wide GPU mesh material table
    /// (maps, non-zero emission, `doubleSided`, transmission/volume/IOR/translucency, or any
    /// per-material manifest key set).
    pub fn needs_table_entry(&self) -> bool {
        self.has_maps()
            || self.emissive != [0.0; 3]
            || self.double_sided
            || self.authored
            || self.grain != GrainMode::Auto
            || (self.transmission.is_finite() && self.transmission > 0.0)
            || (self.translucency.is_finite() && self.translucency > 0.0)
            || (self.ior.is_finite() && (self.ior - 1.5).abs() > 1.0e-4)
            || (self.thickness.is_finite() && self.thickness > 0.0)
            || self.subsurface != SubsurfaceClass::None
            || self.normal_convention != MeshNormalConvention::OpenGl
            || self.sampled_emitter
            || !self.emits_light
    }

    /// Pack into the 64-byte [`GpuMeshMaterial`] uniform record; `absolute` converts local layer
    /// words to registry-global words (leaving [`NO_MESH_TEX`] untouched).
    pub fn to_gpu(&self, absolute: impl Fn(u32) -> u32) -> GpuMeshMaterial {
        let fin = |v: f32| if v.is_finite() { v } else { 0.0 };
        let unorm8 = |x: f32| (fin(x).clamp(0.0, 1.0) * 255.0).round() as u32;
        let transmission = fin(self.transmission).clamp(0.0, 1.0);
        let translucency = fin(self.translucency).clamp(0.0, 1.0);
        let thickness = fin(self.thickness).max(0.0);
        let ior = if self.ior.is_finite() && self.ior >= 1.0001 { self.ior } else { 1.5 };
        let mut f0 = 0u32;
        if self.authored {
            f0 |= MESH_MAT_AUTHORED;
        }
        if transmission > 0.0 {
            f0 |= MESH_MAT_TRANSMISSIVE;
            if thickness <= 0.0 {
                f0 |= MESH_MAT_THIN;
            }
        } else if translucency > 0.0 {
            f0 |= MESH_MAT_TRANSLUCENT_FOLIAGE;
        }
        if self.double_sided {
            f0 |= MESH_MAT_DOUBLE_SIDED;
        }
        match self.grain {
            GrainMode::Auto => {}
            GrainMode::Off => f0 |= MESH_MAT_GRAIN_OFF,
            GrainMode::On => f0 |= MESH_MAT_GRAIN_ON,
        }
        if self.normal_convention == MeshNormalConvention::DirectX {
            f0 |= MESH_MAT_NORMAL_GREEN_DOWN;
        }
        if self.sampled_emitter {
            f0 |= MESH_MAT_SAMPLED_EMITTER;
        }
        if !self.emits_light {
            f0 |= MESH_MAT_NO_LIGHT;
        }
        f0 |= ((self.subsurface as u32) & 0x7) << MESH_MAT_SUBSURFACE_SHIFT;
        let f1 = (unorm8(transmission) << MESH_MAT_TRANSMISSION_SHIFT)
            | (unorm8(translucency) << MESH_MAT_TRANSLUCENCY_SHIFT)
            | (unorm8(self.alpha_cutoff) << MESH_MAT_ALPHA_CUTOFF_SHIFT);
        let (f2, f3) = if transmission > 0.0
            && thickness > 0.0
            && self.attenuation_distance.is_finite()
            && self.attenuation_distance > 0.0
        {
            let ac = [
                fin(self.attenuation_color[0]).clamp(0.0, 1.0),
                fin(self.attenuation_color[1]).clamp(0.0, 1.0),
                fin(self.attenuation_color[2]).clamp(0.0, 1.0),
                1.0,
            ];
            (crate::math::pack_rgba_f32(ac), self.attenuation_distance.to_bits())
        } else {
            (0u32, 0u32)
        };
        GpuMeshMaterial {
            layers: [
                absolute(self.base_layer),
                absolute(self.normal_layer),
                absolute(self.orm_layer),
                absolute(self.emissive_layer),
            ],
            emissive: [
                fin(self.emissive[0]),
                fin(self.emissive[1]),
                fin(self.emissive[2]),
                fin(self.normal_scale),
            ],
            params: [fin(self.roughness), fin(self.metallic), fin(self.occlusion_strength), ior],
            flags: [f0, f1, f2, f3],
        }
    }
}
