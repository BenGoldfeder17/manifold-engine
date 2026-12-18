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
/// Thin-sheet diffuse transmission ([`MeshMaterial::translucency`] above 0 and no transmission):
/// cloth, canvas, paper and leaves alike. The name is historical; it is not limited to foliage.
#[doc(alias = "MESH_MAT_TRANSLUCENT")]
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
///
/// **A material replaces the triangle values.** A material is uploaded to the GPU material table only
/// when [`MeshMaterial::needs_table_entry`] is true (a normal, ORM or emissive map, non-zero emission,
/// `double_sided`, `authored`, transmission, translucency, a non-default IOR, ... : see that method).
/// For the triangles of a part whose material is in the table, physical shading takes roughness,
/// metallic and emission from the material ([`MeshMaterial::roughness`], [`MeshMaterial::metallic`],
/// [`MeshMaterial::emissive`]) and ignores the per-triangle values
/// ([`crate::gltf_mesh::StaticTri::rough_emit`] (roughness and emission packed together) and
/// [`crate::gltf_mesh::StaticTri::metallic`], which [`crate::gltf_mesh::PartBuilder`] writes). The triangle colour (`rgba`) and base texture still
/// apply. Nothing is multiplied together, so set every value you care about on the material. A
/// material that is not in the table (one that differs from the default only in roughness or
/// metallic, say) is not used at all: the triangle values are drawn. Stylised shading uses a table
/// material only when it is `authored`.
///
/// **Defaults.** [`MeshMaterial::default`] is a matte dielectric (roughness 1, metallic 0), so a
/// material built in code with `..MeshMaterial::default()` is not metal unless it says so. With an
/// ORM map the map's roughness and metallic channels are multiplied by these factors: set
/// `metallic: 1.0` for the map to decide (or start from [`MeshMaterial::gltf_default`]).
#[derive(Clone, Debug, PartialEq)]
pub struct MeshMaterial {
    /// glTF material name, or `material<i>` (`i` = glTF material index) when unnamed.
    pub name: String,
    /// Local layer word, as [`crate::gltf_mesh::StaticTri::tex_layer`] (an index into
    /// [`crate::MeshAsset::textures`], or with [`crate::MESH_TEX_LARGE_BIT`] into
    /// [`crate::MeshAsset::large_textures`]); [`NO_MESH_TEX`] = no map. Each of the four layer
    /// fields may instead hold [`crate::shared_layer`]`(word)`, naming a layer of the registry.
    pub base_layer: u32,
    pub normal_layer: u32,
    /// `r` occlusion, `g` roughness, `b` metallic, `a` 255 (linear data).
    pub orm_layer: u32,
    /// sRGB colour, `a` 255.
    pub emissive_layer: u32,
    /// Linear `emissiveFactor` x `KHR_materials_emissive_strength` (HDR, not clamped). Replaces the
    /// triangles' own emission when the material is in the table (see the type's documentation).
    pub emissive: [f32; 3],
    /// `normalTexture.scale` (`1.0` when absent).
    pub normal_scale: f32,
    /// `roughnessFactor` as authored (not quantised). Default `1.0`. Replaces the triangles' roughness
    /// when the material is in the table (see the type's documentation); multiplies the ORM map's
    /// green channel.
    pub roughness: f32,
    /// `metallicFactor` as authored (not quantised). Default `0.0` (a dielectric; glTF's own default
    /// is `1.0`, see [`MeshMaterial::gltf_default`]). Replaces the triangles' metallic when the
    /// material is in the table; multiplies the ORM map's blue channel.
    pub metallic: f32,
    /// `occlusionTexture.strength` (`1.0` when absent).
    pub occlusion_strength: f32,
    /// As [`crate::gltf_mesh::StaticTri::alpha_cutoff`]: `0` opaque, `MASK` its cutoff, `BLEND` `0.5`.
    pub alpha_cutoff: f32,
    /// glTF `doubleSided`: the surface is a two-sided sheet. Every mesh triangle is drawn from both
    /// sides whatever this says (a ray that meets the back is shaded with the normal turned toward
    /// it; there is no back-face culling). The flag does two things: its triangles get
    /// [`crate::TRI_FLAG_DOUBLE_SIDED`], which tells light probes that the back is a real surface
    /// and not the inside of a solid, and an emitter extracted from the material shines from both
    /// sides. A part built in code needs no material for it: [`crate::PartSurface::double_sided`].
    pub double_sided: bool,
    /// Opt-in flag for full authored PBR shading in physical mode.
    pub authored: bool,
    /// Procedural micro-grain override on this material.
    pub grain: GrainMode,
    /// Thin-walled or volumetric transmission factor in `0..=1` (`KHR_materials_transmission`).
    /// Glass is shaded in physical mode only. Its reflection follows the mirror direction with the
    /// Fresnel weight at every roughness, and the ray through it goes straight (thin) or is
    /// refracted once (solid): this is not a microfacet transmission lobe. Above roughness `0.06`
    /// both fade into the blurred light the light probes hold for the same directions, fully at
    /// roughness `0.6` (and from there on, where no reflection ray is traced), so frosted glass
    /// shows a soft, steady glow of what is behind it rather than a blurred image. That blur is
    /// wider than a real rough lobe: a frosted pane in front of a dark surface in a bright room reads
    /// brighter than the surface.
    pub transmission: f32,
    /// Index of refraction (`KHR_materials_ior`, default `1.5`).
    pub ior: f32,
    /// Volume thickness factor in metres (`KHR_materials_volume`: `<= 0` thin glass, `> 0` solid glass).
    pub thickness: f32,
    /// Beer-Lambert attenuation distance in metres (`KHR_materials_volume`, `f32::INFINITY` = none).
    pub attenuation_distance: f32,
    /// Linear Beer-Lambert attenuation colour (`KHR_materials_volume`, default `[1.0; 3]`).
    pub attenuation_color: [f32; 3],
    /// Thin-sheet diffuse transmission in `0..=1`, for any thin material: cloth, canvas, paper,
    /// leaves. It is the share of the light reaching the sheet's far side that leaves its near side
    /// diffusely, tinted by the base colour. In physical shading this covers the sun, local lights
    /// and the sky and bounce light the probes hold, and a sheet lit from one side lights what
    /// is on its other side (the floor inside a sunlit tent). A sheet gives out no more light than it
    /// receives: in physical shading the lit side reflects `1 - translucency` of the light on it
    /// (so `1.0` reflects nothing) and the other side receives the `translucency` share, tinted by
    /// the base colour. A translucent material also counts as a two-sided sheet for the light
    /// probes. Not modelled: shadows of the sheet stay opaque (no beam or tinted patch behind it),
    /// and reflection and bounce rays do not see local lights through it. Stylised shading ignores
    /// it, and it is ignored when `transmission` is above 0.
    #[doc(alias = "cloth")]
    pub translucency: f32,
    /// Subsurface scattering class: a softer, per-channel diffuse falloff in physical shading (see
    /// [`SubsurfaceClass`]). Ignored when `transmission` or `translucency` is above 0, and by
    /// stylised shading. For light passing through thin sheets use [`MeshMaterial::translucency`].
    pub subsurface: SubsurfaceClass,
    /// Green-channel convention of this material's normal map.
    pub normal_convention: MeshNormalConvention,
    /// Opt-in flag promoting this material to an extracted physical area light (`MESH_MAT_SAMPLED_EMITTER`)
    /// even when its emitted luminance is below [`crate::EMISSIVE_MESH_THRESHOLD_NITS`].
    pub sampled_emitter: bool,
    /// Shadow rays stop at this material's triangles (default `true`). `false` sets
    /// [`crate::TRI_FLAG_NO_SHADOW`] on them: the per-material form of
    /// [`crate::bvh::RayMask::NO_SHADOW`] (e.g. leaf cards that cast no shadow on a trunk that does).
    pub casts_shadow: bool,
    /// Reflection, GI and probe rays stop at this material's triangles (default `true`). `false`
    /// sets [`crate::TRI_FLAG_NO_SECONDARY`] on them: the per-material form of
    /// [`crate::bvh::RayMask::NO_SECONDARY`].
    pub visible_to_secondary: bool,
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

/// Subsurface scattering class (`assets.toml` key `subsurface`): light that enters the surface and
/// leaves it nearby, which softens the diffuse falloff toward the terminator and, where one colour
/// scatters further than the others, tints it (the red band of skin).
///
/// Physical shading (primary hits, reflections, bounce light and probes, and the CPU reference
/// integrator) replaces Lambert's cosine with [`SubsurfaceClass::diffuse_response`]: per colour
/// channel `cos (1 + w) / ((cos + w) N(w))`, where `w` is the channel's wrap
/// ([`SubsurfaceClass::scatter_wrap`]; smaller = more scattering) and `N(w)` keeps the energy
/// (under even light from every side the surface reflects exactly its albedo, as Lambert does).
/// Light is still taken on the lit side only (it does not wrap past the terminator into the
/// shadow, which a ray-traced shadow would cut off anyway), so the response is 0 at grazing light
/// and rises faster than the cosine: the lit side is flatter and the terminator softer, with the
/// channels that scatter more carrying further toward it. Sky and bounce light from the probes are
/// softened the same way (their directional part is scaled by [`SubsurfaceClass::irradiance_band1`]).
/// The class applies to materials without `transmission` or `translucency` (those are shaded as
/// glass or as translucent sheets). Stylised shading ignores it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SubsurfaceClass {
    /// Lambert diffuse (no scattering).
    #[default]
    None,
    /// Red scatters far, green less, blue least: soft, warm terminators.
    Skin,
    /// Strong, nearly even scattering: soft and slightly warm.
    Wax,
    /// Mild, nearly neutral scattering.
    Marble,
}

/// Per-channel wrap of [`SubsurfaceClass::Skin`] (linear RGB; `SUBSURFACE_WRAP_SKIN` in the shaders).
pub const SUBSURFACE_WRAP_SKIN: [f32; 3] = [0.35, 1.0, 1.6];
/// Per-channel wrap of [`SubsurfaceClass::Wax`] (`SUBSURFACE_WRAP_WAX` in the shaders).
pub const SUBSURFACE_WRAP_WAX: [f32; 3] = [0.2, 0.3, 0.45];
/// Per-channel wrap of [`SubsurfaceClass::Marble`] (`SUBSURFACE_WRAP_MARBLE` in the shaders).
pub const SUBSURFACE_WRAP_MARBLE: [f32; 3] = [0.5, 0.55, 0.6];

/// `N(w) = 2 (1 + w) (1 - w ln((1 + w) / w))`: the hemisphere integral of `x (1 + w) / (x + w)`
/// over `pi`, so dividing by it keeps the energy of the Lambert lobe.
fn subsurface_norm(w: f64) -> f64 {
    2.0 * (1.0 + w) * (1.0 - w * ((1.0 + w) / w).ln())
}

impl SubsurfaceClass {
    /// The class packed in a [`GpuMeshMaterial`]'s `flags[0]` (bits 8-10, [`MESH_MAT_SUBSURFACE_SHIFT`]);
    /// an unknown value reads as `None`.
    pub fn from_gpu_flags(flags0: u32) -> Self {
        match (flags0 >> MESH_MAT_SUBSURFACE_SHIFT) & 0x7 {
            1 => Self::Skin,
            2 => Self::Wax,
            3 => Self::Marble,
            _ => Self::None,
        }
    }

    /// Per-channel wrap `w` of the class's diffuse response (linear RGB), `None` for Lambert.
    pub fn scatter_wrap(self) -> Option<[f32; 3]> {
        match self {
            Self::None => None,
            Self::Skin => Some(SUBSURFACE_WRAP_SKIN),
            Self::Wax => Some(SUBSURFACE_WRAP_WAX),
            Self::Marble => Some(SUBSURFACE_WRAP_MARBLE),
        }
    }

    /// The diffuse response to light arriving at cosine `cos` to the normal, per channel: what
    /// replaces Lambert's `cos` (so the diffuse radiance is `albedo * E * response / pi` for a
    /// light of irradiance `E` at normal incidence). `cos` is clamped to `0..=1`; `None` returns
    /// `cos` itself.
    pub fn diffuse_response(self, cos: f32) -> [f32; 3] {
        let x = f64::from(cos.clamp(0.0, 1.0));
        match self.scatter_wrap() {
            None => [x as f32; 3],
            Some(w) => w.map(|w| {
                let w = f64::from(w);
                (x * (1.0 + w) / ((x + w) * subsurface_norm(w))) as f32
            }),
        }
    }

    /// [`SubsurfaceClass::diffuse_response`] divided by `cos` (finite at `cos = 0`): the factor a
    /// cosine-weighted sample of the diffuse lobe is multiplied by.
    pub fn diffuse_ratio(self, cos: f32) -> [f32; 3] {
        let x = f64::from(cos.clamp(0.0, 1.0));
        match self.scatter_wrap() {
            None => [1.0; 3],
            Some(w) => w.map(|w| {
                let w = f64::from(w);
                ((1.0 + w) / ((x + w) * subsurface_norm(w))) as f32
            }),
        }
    }

    /// Ratio of the response's first spherical-harmonic band to Lambert's (`1` for `None`): an L1
    /// irradiance field `E(n) = a + b . n` gives the class `a + band1 * b . n`.
    pub fn irradiance_band1(self) -> [f32; 3] {
        match self.scatter_wrap() {
            None => [1.0; 3],
            Some(w) => w.map(|w| {
                let w = f64::from(w);
                let lg = ((1.0 + w) / w).ln();
                (3.0 * (1.0 + w) * (0.5 - w + w * w * lg) / subsurface_norm(w)) as f32
            }),
        }
    }
}

impl Default for MeshMaterial {
    /// A matte dielectric without maps: roughness `1.0`, metallic `0.0`. This differs from the glTF
    /// specification's default material, which is metallic `1.0` ([`MeshMaterial::gltf_default`]); the
    /// importer always writes both factors, so imported files are not affected.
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
            metallic: 0.0,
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
            casts_shadow: true,
            visible_to_secondary: true,
            emits_light: true,
        }
    }
}

impl MeshMaterial {
    /// The glTF 2.0 specification's default factors: roughness `1.0` and metallic `1.0`, everything
    /// else as [`MeshMaterial::default`]. Use it for a material whose ORM map should decide roughness
    /// and metallic on its own.
    pub fn gltf_default() -> Self {
        Self { metallic: 1.0, ..Self::default() }
    }

    /// This material with the given roughness and metallic factors (each clamped to `0..=1`; a
    /// non-finite value is left unchanged). A convenience for materials built in code, where these
    /// replace the triangles' own values once the material is in the table.
    #[must_use]
    pub fn with_surface(mut self, roughness: f32, metallic: f32) -> Self {
        if roughness.is_finite() {
            self.roughness = roughness.clamp(0.0, 1.0);
        }
        if metallic.is_finite() {
            self.metallic = metallic.clamp(0.0, 1.0);
        }
        self
    }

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
