//! Scene description, lighting, and texture references for the CPU path-traced reference.

use crate::env::GRADIENT_SUN_RADIUS_MAX;
use manifold_assets::{GpuBvhNode, GpuMeshInst, GpuMeshMaterial, GpuMeshTri, MeshGpuFrame};
use manifold_core::world::{CellId, World};
use std::f32::consts::{PI, TAU};
use std::fmt;
use std::sync::Arc;

/// Rec. 709 luminance weights for linear RGB.
pub const REF_LUMA: [f32; 3] = [0.2126, 0.7152, 0.0722];

/// Default portal-unfolded reach of a point light, in cells.
pub const REF_DEFAULT_LIGHT_REACH: f32 = 64.0;

/// Maximum cell images collected by `unfold_within` for one light before truncation.
pub const REF_LIGHT_UNFOLD_MAX_CELLS: usize = 16_384;

/// Maximum arrival distance error (cells) between a shadow ray endpoint and a light's source point.
pub const REF_ARRIVAL_TOLERANCE: f32 = 1.0e-3;

/// Maximum light images evaluated directly at a single path vertex before uniform subsampling.
pub const REF_MAX_LIGHT_IMAGES_PER_VERTEX: usize = 64;

/// Surface normal offset (cells) applied to spawned secondary and shadow rays.
pub const REF_RAY_OFFSET: f32 = 2.0e-4;

/// Maximum transmissive glass crossings permitted along one path or shadow ray.
pub const REF_MAX_GLASS_CROSSINGS: u32 = 16;

/// Default radiance in cd/m^2 per unit of glTF material emissive factor (`STYL_TO_NITS = 614.4`).
pub const REF_MESH_EMISSIVE_NITS: f32 = 614.4;

/// Rec. 709 luminance of a linear RGB colour or radiance.
#[inline]
pub fn luminance(c: [f32; 3]) -> f32 {
    REF_LUMA[0] * c[0] + REF_LUMA[1] * c[1] + REF_LUMA[2] * c[2]
}

/// Which BSDF a surface uses.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BsdfModel {
    /// Physical GGX + multi-scatter compensation + energy-conserving Lambert (`brdf` module).
    #[default]
    Physical,
    /// Pure Lambertian reflectance `base_color / pi` (for analytic tests).
    Lambert,
}

/// A constant cell material shaded by the reference.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RefConstMaterial {
    /// Linear base colour, each channel in `0..=1`.
    pub base_color: [f32; 3],
    /// Perceptual roughness in `0..=1`.
    pub roughness: f32,
    /// Metallic factor in `0..=1`.
    pub metallic: f32,
    /// Emitted radiance in cd/m^2, non-negative linear RGB.
    pub emission: [f32; 3],
    /// BSDF model used to shade the surface.
    pub model: BsdfModel,
}

impl RefConstMaterial {
    /// Pure Lambertian surface of uniform grey albedo `a`, with zero emission.
    pub fn lambert(a: f32) -> Self {
        Self { base_color: [a; 3], roughness: 1.0, metallic: 0.0, emission: [0.0; 3], model: BsdfModel::Lambert }
    }

    /// Physical surface with linear `base_color`, perceptual `roughness`, `metallic`, and zero emission.
    pub fn physical(base_color: [f32; 3], roughness: f32, metallic: f32) -> Self {
        Self { base_color, roughness, metallic, emission: [0.0; 3], model: BsdfModel::Physical }
    }

    pub(crate) fn validate(&self, label: &str) -> Result<(), String> {
        for (c, &v) in self.base_color.iter().enumerate() {
            if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                return Err(format!("{label}.base_color[{c}] must be finite in 0..=1, got {v}"));
            }
        }
        if !self.roughness.is_finite() || !(0.0..=1.0).contains(&self.roughness) {
            return Err(format!("{label}.roughness must be finite in 0..=1, got {}", self.roughness));
        }
        if !self.metallic.is_finite() || !(0.0..=1.0).contains(&self.metallic) {
            return Err(format!("{label}.metallic must be finite in 0..=1, got {}", self.metallic));
        }
        for (c, &v) in self.emission.iter().enumerate() {
            if !v.is_finite() || v < 0.0 {
                return Err(format!("{label}.emission[{c}] must be finite and >= 0, got {v}"));
            }
        }
        Ok(())
    }
}

/// One cell material's override texture set (albedo, normal, ORM layers).
#[derive(Clone, Copy, Debug)]
pub struct RefCellOverride<'a> {
    /// Square RGBA8 albedo map (`side * side * 4` bytes, sRGB-encoded RGB).
    pub albedo: &'a [u8],
    /// Square RGBA8 tangent-space normal map (`side * side * 4` bytes, linear).
    pub normal: &'a [u8],
    /// Square RGBA8 ORM map (`side * side * 4` bytes, linear: R occlusion, G roughness, B metallic, A emission mask).
    pub orm: &'a [u8],
    /// Side length in texels (power of two `>= 1`).
    pub side: u32,
    /// Texture tile size in cells, in `(0, 1]` (`uv = fract(uv / scale)`).
    pub scale: f32,
    /// Emitted radiance in cd/m^2 where ORM alpha is `1.0` (linear RGB, non-negative).
    pub emission: [f32; 3],
    /// True for DirectX (`+Y` image-down) normal maps, false for OpenGL (`+Y` image-up).
    pub normal_y_down: bool,
    /// True when the texture's vertical coordinate is flipped upright (`v = 1 - v`).
    pub upright: bool,
}

impl RefCellOverride<'_> {
    pub(crate) fn validate(&self, label: &str) -> Result<(), String> {
        if self.side == 0 || !self.side.is_power_of_two() {
            return Err(format!("{label}.side must be a power of two >= 1, got {}", self.side));
        }
        let expected = (self.side as usize)
            .checked_mul(self.side as usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| format!("{label}.side {} overflows byte count", self.side))?;
        if self.albedo.len() != expected {
            return Err(format!("{label}.albedo length {} != {expected}", self.albedo.len()));
        }
        if self.normal.len() != expected {
            return Err(format!("{label}.normal length {} != {expected}", self.normal.len()));
        }
        if self.orm.len() != expected {
            return Err(format!("{label}.orm length {} != {expected}", self.orm.len()));
        }
        if !self.scale.is_finite() || self.scale <= 0.0 || self.scale > 64.0 {
            return Err(format!("{label}.scale must be finite in (0, 64], got {}", self.scale));
        }
        for (c, &v) in self.emission.iter().enumerate() {
            if !v.is_finite() || v < 0.0 {
                return Err(format!("{label}.emission[{c}] must be finite and >= 0, got {v}"));
            }
        }
        Ok(())
    }
}

/// Texture layers read by the reference, grouped by `tex_layer` class (256, 1024, and 2048 classes).
///
/// Each layer is square RGBA8 (`side = sqrt(len / 4)`). Empty vectors mean no textures in that class.
#[derive(Clone, Debug, Default)]
pub struct RefTextures<'a> {
    /// Class `0` (standard 256x256) RGBA8 layers.
    pub small: Vec<&'a [u8]>,
    /// Class `MESH_TEX_LARGE_BIT` (1024x1024) RGBA8 layers.
    pub large: Vec<&'a [u8]>,
    /// Class `MESH_TEX_HUGE_BITS` (2048x2048) RGBA8 layers.
    pub huge: Vec<&'a [u8]>,
}

/// Uniform solar disc of angular radius `angular_radius` centred at `dir_root`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RefSun {
    /// Unit direction toward the sun in the root (camera-cell) chart.
    pub dir_root: [f32; 3],
    /// Angular radius of the solar disc in radians, in `(0, 0.5]` (the largest the renderer uses:
    /// its gradient sun is clamped there, its physical sun and moon to `0.2`).
    pub angular_radius: f32,
    /// Constant linear RGB radiance of the disc, in cd/m^2.
    pub radiance: [f32; 3],
}

impl RefSun {
    /// Construct a sun disc from normal-incidence illuminance (lux) and linear RGB tint.
    ///
    /// `color` is normalised to unit luminance first (an all-zero colour defaults to white), so
    /// `luminance(radiance) * pi * sin^2(angular_radius) == illuminance_lux`.
    pub fn from_illuminance(dir_root: [f32; 3], angular_radius: f32, illuminance_lux: f32, color: [f32; 3]) -> Self {
        let lum = luminance(color);
        let unit_color = if lum > 0.0 && lum.is_finite() {
            [color[0] / lum, color[1] / lum, color[2] / lum]
        } else {
            [1.0, 1.0, 1.0]
        };
        let radiance = if angular_radius > 0.0 && angular_radius.is_finite() && illuminance_lux.is_finite() {
            let s = f64::from(angular_radius).sin();
            let proj_solid = std::f64::consts::PI * s * s;
            let scale = f64::from(illuminance_lux) / proj_solid;
            [
                (f64::from(unit_color[0]) * scale) as f32,
                (f64::from(unit_color[1]) * scale) as f32,
                (f64::from(unit_color[2]) * scale) as f32,
            ]
        } else {
            [0.0; 3]
        };
        Self { dir_root, angular_radius, radiance }
    }

    /// Normal-incidence illuminance in lux (`luminance(radiance) * pi * sin^2(angular_radius)`).
    pub fn illuminance(&self) -> f32 {
        let s = f64::from(self.angular_radius).sin();
        (f64::from(luminance(self.radiance)) * std::f64::consts::PI * s * s) as f32
    }

    /// `1 - cos(angular_radius)` computed in `f64` as `2 * sin^2(angular_radius / 2)` without cancellation.
    pub(crate) fn one_minus_cos_f64(&self) -> f64 {
        let sh = (0.5 * f64::from(self.angular_radius)).sin();
        2.0 * sh * sh
    }

    /// True if unit root-frame direction `dir_root` lies inside the solar disc.
    pub(crate) fn contains_dir(&self, dir_root: [f32; 3]) -> bool {
        let dot = f64::from(dir_root[0]) * f64::from(self.dir_root[0])
            + f64::from(dir_root[1]) * f64::from(self.dir_root[1])
            + f64::from(dir_root[2]) * f64::from(self.dir_root[2]);
        1.0 - dot <= self.one_minus_cos_f64()
    }

    /// Solid-angle sampling PDF `1 / (2 * pi * (1 - cos(radius)))`.
    pub(crate) fn cone_pdf(&self) -> f32 {
        (1.0 / (std::f64::consts::TAU * self.one_minus_cos_f64())) as f32
    }

    pub(crate) fn validate(&self) -> Result<(), String> {
        if !self.angular_radius.is_finite()
            || self.angular_radius <= 0.0
            || self.angular_radius > GRADIENT_SUN_RADIUS_MAX
        {
            return Err(format!("sky.sun.angular_radius must be finite in (0, 0.5], got {}", self.angular_radius));
        }
        for (c, &v) in self.dir_root.iter().enumerate() {
            if !v.is_finite() {
                return Err(format!("sky.sun.dir_root[{c}] must be finite, got {v}"));
            }
        }
        let len = (self.dir_root[0] * self.dir_root[0]
            + self.dir_root[1] * self.dir_root[1]
            + self.dir_root[2] * self.dir_root[2])
            .sqrt();
        if (len - 1.0).abs() > 1.0e-3 {
            return Err(format!("sky.sun.dir_root must be unit length, got length {len}"));
        }
        for (c, &v) in self.radiance.iter().enumerate() {
            if !v.is_finite() || v < 0.0 {
                return Err(format!("sky.sun.radiance[{c}] must be finite and >= 0, got {v}"));
            }
        }
        Ok(())
    }
}

/// An equirectangular environment image in linear RGB cd/m^2, row 0 at the zenith (`+z`).
#[derive(Clone, Debug, PartialEq)]
pub struct RefEquirect {
    /// Image width in texels (longitude, wraps).
    pub width: u32,
    /// Image height in texels (colatitude from zenith, clamps).
    pub height: u32,
    /// Row-major linear RGB radiance texels (`width * height`).
    pub texels: Vec<[f32; 3]>,
}

impl RefEquirect {
    /// Bilinear lookup of unit root-frame direction `dir_root`.
    ///
    /// Uses `u = 0.5 + atan2(d.y, d.x) / (2 * pi)` (wrapped) and `v = acos(clamp(d.z, -1, 1)) / pi`
    /// (clamped), with texel `(i, j)` centred at `((i + 0.5) / width, (j + 0.5) / height)`.
    pub fn lookup(&self, dir_root: [f32; 3]) -> [f32; 3] {
        let Some(expected) = (self.width as usize).checked_mul(self.height as usize) else {
            return [0.0; 3];
        };
        if self.width == 0 || self.height == 0 || self.texels.len() != expected {
            return [0.0; 3];
        }
        let len = (dir_root[0] * dir_root[0] + dir_root[1] * dir_root[1] + dir_root[2] * dir_root[2]).sqrt();
        let d = if len > 1.0e-12 { [dir_root[0] / len, dir_root[1] / len, dir_root[2] / len] } else { [0.0, 0.0, 1.0] };
        let u = (0.5 + d[1].atan2(d[0]) / TAU).rem_euclid(1.0);
        let v = (d[2].clamp(-1.0, 1.0).acos() / PI).clamp(0.0, 1.0);
        let w = self.width as i32;
        let h = self.height as i32;
        let fx = u * self.width as f32 - 0.5;
        let fy = v * self.height as f32 - 0.5;
        let i0 = fx.floor() as i32;
        let j0 = fy.floor() as i32;
        let tx = fx - i0 as f32;
        let ty = fy - j0 as f32;
        let x0 = i0.rem_euclid(w) as usize;
        let x1 = (i0 + 1).rem_euclid(w) as usize;
        let y0 = j0.clamp(0, h - 1) as usize;
        let y1 = (j0 + 1).clamp(0, h - 1) as usize;
        let stride = self.width as usize;
        let c00 = self.texels[y0 * stride + x0];
        let c10 = self.texels[y0 * stride + x1];
        let c01 = self.texels[y1 * stride + x0];
        let c11 = self.texels[y1 * stride + x1];
        let w00 = (1.0 - tx) * (1.0 - ty);
        let w10 = tx * (1.0 - ty);
        let w01 = (1.0 - tx) * ty;
        let w11 = tx * ty;
        [
            c00[0] * w00 + c10[0] * w10 + c01[0] * w01 + c11[0] * w11,
            c00[1] * w00 + c10[1] * w10 + c01[1] * w01 + c11[1] * w11,
            c00[2] * w00 + c10[2] * w10 + c01[2] * w01 + c11[2] * w11,
        ]
    }

    pub(crate) fn validate(&self) -> Result<(), String> {
        if self.width == 0 || self.height == 0 {
            return Err(format!("sky.environment equirect dimensions must be > 0, got {}x{}", self.width, self.height));
        }
        let expected = (self.width as usize).checked_mul(self.height as usize);
        if expected != Some(self.texels.len()) {
            return Err(format!(
                "sky.environment equirect texel count {} does not match {}x{}",
                self.texels.len(),
                self.width,
                self.height
            ));
        }
        for (i, t) in self.texels.iter().enumerate() {
            for (c, &v) in t.iter().enumerate() {
                if !v.is_finite() || v < 0.0 {
                    return Err(format!("sky.environment equirect texel[{i}][{c}] must be finite and >= 0, got {v}"));
                }
            }
        }
        Ok(())
    }
}

/// Sky radiance arriving in a root-frame direction (excluding the sun disc).
#[derive(Clone, Default)]
pub enum RefEnvironment {
    /// Zero radiance everywhere.
    #[default]
    Black,
    /// Constant linear RGB radiance (cd/m^2) in every direction.
    Constant([f32; 3]),
    /// Procedural callback mapping a unit root-frame direction to linear RGB radiance (cd/m^2).
    Function(Arc<dyn Fn([f32; 3]) -> [f32; 3] + Send + Sync>),
    /// Bilinear equirectangular radiance map.
    Equirect(RefEquirect),
}

impl fmt::Debug for RefEnvironment {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Black => f.write_str("Black"),
            Self::Constant(c) => f.debug_tuple("Constant").field(c).finish(),
            Self::Function(_) => f.write_str("Function"),
            Self::Equirect(eq) => f.debug_tuple("Equirect").field(eq).finish(),
        }
    }
}

impl RefEnvironment {
    /// Evaluate environment radiance (cd/m^2) for a unit direction in the root chart.
    pub fn radiance(&self, dir_root: [f32; 3]) -> [f32; 3] {
        match self {
            Self::Black => [0.0; 3],
            Self::Constant(c) => *c,
            Self::Function(f) => f(dir_root),
            Self::Equirect(eq) => eq.lookup(dir_root),
        }
    }

    pub(crate) fn validate(&self) -> Result<(), String> {
        match self {
            Self::Black | Self::Function(_) => Ok(()),
            Self::Constant(c) => {
                for (i, &v) in c.iter().enumerate() {
                    if !v.is_finite() || v < 0.0 {
                        return Err(format!("sky.environment constant[{i}] must be finite and >= 0, got {v}"));
                    }
                }
                Ok(())
            }
            Self::Equirect(eq) => eq.validate(),
        }
    }
}

/// Sky lighting combining an optional sun disc and an environment radiance source.
#[derive(Clone, Default, Debug)]
pub struct RefSky {
    /// Optional uniform solar disc sampled with next-event estimation and MIS.
    pub sun: Option<RefSun>,
    /// Sky dome radiance collected when rays escape to the sky.
    pub environment: RefEnvironment,
}

/// An analytic light explicitly sampled by next-event estimation (area lights are also visible to
/// camera and secondary rays when `visible` is true).
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum RefLight {
    /// Isotropic point light in `cell`'s chart with luminous intensity `intensity` (cd, linear RGB)
    /// and inverse-square falloff in metres (`distance_cells * CELL_METERS`), unfolded across
    /// portals within `reach` cells.
    Point {
        /// Cell containing the point light.
        cell: CellId,
        /// Position of the point light in `cell`'s local chart.
        pos: [f32; 3],
        /// Luminous intensity in candela (linear RGB, non-negative).
        intensity: [f32; 3],
        /// Maximum portal-unfolded reach in cells.
        reach: f32,
    },
    /// Spot light in `cell`'s chart with Hermite smoothstep cone profile
    /// `I(theta) = intensity * smoothstep(cos_outer, cos_inner, cos(theta))` and inverse-square
    /// falloff in metres.
    Spot {
        /// Cell containing the spot light.
        cell: CellId,
        /// Position of the spot light in `cell`'s local chart.
        pos: [f32; 3],
        /// Unit forward direction of the spot cone in `cell`'s local chart.
        dir: [f32; 3],
        /// Peak luminous intensity along `dir` in candela (linear RGB, non-negative).
        intensity: [f32; 3],
        /// Cosine of the inner full-intensity half-angle (`cos_outer < cos_inner <= 1`).
        cos_inner: f32,
        /// Cosine of the outer cutoff half-angle (`-1 <= cos_outer < cos_inner`).
        cos_outer: f32,
        /// Maximum portal-unfolded reach in cells.
        reach: f32,
    },
    /// Parallelogram area light centred at `centre` spanned by `+/- half_u`, `+/- half_v`, with
    /// front normal `normalize(half_u x half_v)` and uniform radiance in cd/m^2.
    Rect {
        /// Cell containing the rectangle centre.
        cell: CellId,
        /// Centre in `cell`'s local chart.
        centre: [f32; 3],
        /// First half-edge vector in `cell`'s local chart.
        half_u: [f32; 3],
        /// Second half-edge vector in `cell`'s local chart.
        half_v: [f32; 3],
        /// Uniform linear RGB radiance in cd/m^2 (non-negative).
        radiance: [f32; 3],
        /// Emit from both sides when true, front side only when false.
        two_sided: bool,
        /// Visible to camera and secondary rays (with MIS) when true.
        visible: bool,
        /// Maximum portal-unfolded reach in cells (`>= half-diagonal`).
        reach: f32,
    },
    /// Circular disc area light of `radius` about `centre` facing `normal`, uniform radiance in cd/m^2.
    Disc {
        /// Cell containing the disc centre.
        cell: CellId,
        /// Centre in `cell`'s local chart.
        centre: [f32; 3],
        /// Unit front normal in `cell`'s local chart.
        normal: [f32; 3],
        /// Disc radius in cells (`> 0`).
        radius: f32,
        /// Uniform linear RGB radiance in cd/m^2 (non-negative).
        radiance: [f32; 3],
        /// Emit from both sides when true, front side only when false.
        two_sided: bool,
        /// Visible to camera and secondary rays (with MIS) when true.
        visible: bool,
        /// Maximum portal-unfolded reach in cells (`>= radius`).
        reach: f32,
    },
    /// Spherical area light of uniform radiance in cd/m^2.
    Sphere {
        /// Cell containing the sphere centre.
        cell: CellId,
        /// Centre in `cell`'s local chart.
        centre: [f32; 3],
        /// Sphere radius in cells (`> 0`).
        radius: f32,
        /// Uniform linear RGB radiance in cd/m^2 (non-negative).
        radiance: [f32; 3],
        /// Visible to camera and secondary rays (with MIS) when true.
        visible: bool,
        /// Maximum portal-unfolded reach in cells (`>= radius`).
        reach: f32,
    },
}

impl RefLight {
    /// Construct a point light with the default reach [`REF_DEFAULT_LIGHT_REACH`].
    pub fn point(cell: CellId, pos: [f32; 3], intensity: [f32; 3]) -> Self {
        Self::Point { cell, pos, intensity, reach: REF_DEFAULT_LIGHT_REACH }
    }

    /// Construct a spot light with the default reach [`REF_DEFAULT_LIGHT_REACH`].
    pub fn spot(
        cell: CellId,
        pos: [f32; 3],
        dir: [f32; 3],
        intensity: [f32; 3],
        cos_inner: f32,
        cos_outer: f32,
    ) -> Self {
        Self::Spot { cell, pos, dir, intensity, cos_inner, cos_outer, reach: REF_DEFAULT_LIGHT_REACH }
    }

    /// Construct a visible parallelogram area light with the default reach [`REF_DEFAULT_LIGHT_REACH`].
    pub fn rect(
        cell: CellId,
        centre: [f32; 3],
        half_u: [f32; 3],
        half_v: [f32; 3],
        radiance: [f32; 3],
        two_sided: bool,
    ) -> Self {
        Self::Rect { cell, centre, half_u, half_v, radiance, two_sided, visible: true, reach: REF_DEFAULT_LIGHT_REACH }
    }

    /// Construct a visible disc area light with the default reach [`REF_DEFAULT_LIGHT_REACH`].
    pub fn disc(
        cell: CellId,
        centre: [f32; 3],
        normal: [f32; 3],
        radius: f32,
        radiance: [f32; 3],
        two_sided: bool,
    ) -> Self {
        Self::Disc { cell, centre, normal, radius, radiance, two_sided, visible: true, reach: REF_DEFAULT_LIGHT_REACH }
    }

    /// Construct a visible sphere area light with the default reach [`REF_DEFAULT_LIGHT_REACH`].
    pub fn sphere(cell: CellId, centre: [f32; 3], radius: f32, radiance: [f32; 3]) -> Self {
        Self::Sphere { cell, centre, radius, radiance, visible: true, reach: REF_DEFAULT_LIGHT_REACH }
    }

    pub(crate) fn validate(&self, idx: usize, world_len: usize) -> Result<(), String> {
        let check_cell = |cell: CellId| -> Result<(), String> {
            if (cell as usize) >= world_len {
                Err(format!("lights[{idx}].cell {cell} is out of range for world of {world_len} cells"))
            } else {
                Ok(())
            }
        };
        let check_vec_finite = |name: &str, v: [f32; 3]| -> Result<(), String> {
            for (c, &x) in v.iter().enumerate() {
                if !x.is_finite() {
                    return Err(format!("lights[{idx}].{name}[{c}] must be finite, got {x}"));
                }
            }
            Ok(())
        };
        let check_unit = |name: &str, v: [f32; 3]| -> Result<(), String> {
            check_vec_finite(name, v)?;
            let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            if (len - 1.0).abs() > 1.0e-3 {
                return Err(format!("lights[{idx}].{name} must be unit length, got length {len}"));
            }
            Ok(())
        };
        let check_rgb_nonneg = |name: &str, v: [f32; 3]| -> Result<(), String> {
            for (c, &x) in v.iter().enumerate() {
                if !x.is_finite() || x < 0.0 {
                    return Err(format!("lights[{idx}].{name}[{c}] must be finite and >= 0, got {x}"));
                }
            }
            Ok(())
        };
        let check_reach = |reach: f32, extent: f32| -> Result<(), String> {
            if !reach.is_finite() || reach < extent {
                return Err(format!("lights[{idx}].reach must be finite and >= {extent}, got {reach}"));
            }
            Ok(())
        };

        match *self {
            Self::Point { cell, pos, intensity, reach } => {
                check_cell(cell)?;
                check_vec_finite("pos", pos)?;
                check_rgb_nonneg("intensity", intensity)?;
                check_reach(reach, 0.0)
            }
            Self::Spot { cell, pos, dir, intensity, cos_inner, cos_outer, reach } => {
                check_cell(cell)?;
                check_vec_finite("pos", pos)?;
                check_unit("dir", dir)?;
                check_rgb_nonneg("intensity", intensity)?;
                if !cos_outer.is_finite()
                    || !cos_inner.is_finite()
                    || cos_outer < -1.0
                    || cos_inner > 1.0
                    || cos_outer >= cos_inner
                {
                    return Err(format!(
                        "lights[{idx}] requires -1 <= cos_outer < cos_inner <= 1, got cos_outer={cos_outer}, cos_inner={cos_inner}"
                    ));
                }
                check_reach(reach, 0.0)
            }
            Self::Rect { cell, centre, half_u, half_v, radiance, reach, .. } => {
                check_cell(cell)?;
                check_vec_finite("centre", centre)?;
                check_vec_finite("half_u", half_u)?;
                check_vec_finite("half_v", half_v)?;
                let cx = half_u[1] * half_v[2] - half_u[2] * half_v[1];
                let cy = half_u[2] * half_v[0] - half_u[0] * half_v[2];
                let cz = half_u[0] * half_v[1] - half_u[1] * half_v[0];
                let area_mag = (cx * cx + cy * cy + cz * cz).sqrt();
                if area_mag <= 1.0e-8 {
                    return Err(format!("lights[{idx}] half_u and half_v must be non-zero and non-parallel"));
                }
                check_rgb_nonneg("radiance", radiance)?;
                let d1 = [half_u[0] + half_v[0], half_u[1] + half_v[1], half_u[2] + half_v[2]];
                let d2 = [half_u[0] - half_v[0], half_u[1] - half_v[1], half_u[2] - half_v[2]];
                let extent = (d1[0] * d1[0] + d1[1] * d1[1] + d1[2] * d1[2])
                    .sqrt()
                    .max((d2[0] * d2[0] + d2[1] * d2[1] + d2[2] * d2[2]).sqrt());
                check_reach(reach, extent)
            }
            Self::Disc { cell, centre, normal, radius, radiance, reach, .. } => {
                check_cell(cell)?;
                check_vec_finite("centre", centre)?;
                check_unit("normal", normal)?;
                if !radius.is_finite() || radius <= 0.0 {
                    return Err(format!("lights[{idx}].radius must be finite and > 0, got {radius}"));
                }
                check_rgb_nonneg("radiance", radiance)?;
                check_reach(reach, radius)
            }
            Self::Sphere { cell, centre, radius, radiance, reach, .. } => {
                check_cell(cell)?;
                check_vec_finite("centre", centre)?;
                if !radius.is_finite() || radius <= 0.0 {
                    return Err(format!("lights[{idx}].radius must be finite and > 0, got {radius}"));
                }
                check_rgb_nonneg("radiance", radiance)?;
                check_reach(reach, radius)
            }
        }
    }
}

/// Borrowed mesh BVH arrays traced by the reference.
///
/// Instances reference frame-global indices spanning `pool_nodes` / `pool_tris` followed by
/// `nodes` / `tris`, matching the GPU buffer layout.
#[derive(Clone, Copy, Debug)]
pub struct RefMeshes<'a> {
    /// Shared static pool BVH nodes occupying frame-global indices `0..pool_nodes.len()`.
    pub pool_nodes: &'a [GpuBvhNode],
    /// Shared static pool triangles occupying frame-global indices `0..pool_tris.len()`.
    pub pool_tris: &'a [GpuMeshTri],
    /// Dynamic-tail (or flat) stackless BVH nodes starting at `pool_nodes.len()`.
    pub nodes: &'a [GpuBvhNode],
    /// Dynamic-tail (or flat) packed GPU mesh triangles starting at `pool_tris.len()`.
    pub tris: &'a [GpuMeshTri],
    /// Placed mesh instances (including portal duplicates and view models).
    pub instances: &'a [GpuMeshInst],
}

impl<'a> RefMeshes<'a> {
    /// Borrow all mesh arrays (both shared static pool and dynamic tail) from a built [`MeshGpuFrame`].
    pub fn from_frame(frame: &'a MeshGpuFrame) -> Self {
        Self {
            pool_nodes: frame.pool_nodes(),
            pool_tris: frame.pool_tris(),
            nodes: &frame.nodes,
            tris: &frame.tris,
            instances: &frame.instances,
        }
    }

    /// Total BVH node count across the shared static pool and dynamic tail.
    #[inline]
    pub fn node_count(&self) -> usize {
        self.pool_nodes.len() + self.nodes.len()
    }

    /// Total triangle count across the shared static pool and dynamic tail.
    #[inline]
    pub fn tri_count(&self) -> usize {
        self.pool_tris.len() + self.tris.len()
    }

    /// Fetch a BVH node by frame-global index.
    #[inline]
    pub fn node(&self, i: u32) -> Option<&'a GpuBvhNode> {
        let idx = i as usize;
        let pn = self.pool_nodes.len();
        if idx < pn { self.pool_nodes.get(idx) } else { self.nodes.get(idx - pn) }
    }

    /// Fetch a triangle by frame-global index.
    #[inline]
    pub fn tri(&self, i: u32) -> Option<&'a GpuMeshTri> {
        let idx = i as usize;
        let pt = self.pool_tris.len();
        if idx < pt { self.pool_tris.get(idx) } else { self.tris.get(idx - pt) }
    }
}

/// Per-slot R19 world-continuous UV and macro-variation settings for a cell material override.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RefCellWorldUv {
    /// World-UV tile size in cells (`0.0` = disabled / per-cell UV; `(0, 64]` = world UV active).
    pub world_uv_scale: f32,
    /// Periodic macro-noise variation strength (`0.0` = off; `[0, 1]`).
    pub macro_strength: f32,
    /// Warm / cool macro colour variation (`0.0` = off; `[0, 1]`, as uploaded: 8 bits).
    pub macro_hue: f32,
    /// Stochastic tiling strength (`0.0` = off; `[0, 1]`). Image drift (`scroll`) has no twin:
    /// the reference renders every slot at time 0.
    pub anti_tiling: f32,
    /// Blend three projections on steep floors and ceilings (`SurfaceLayout::triplanar`).
    pub triplanar: bool,
}

impl RefCellWorldUv {
    pub(crate) fn validate(&self, label: &str) -> Result<(), String> {
        if !self.world_uv_scale.is_finite() || self.world_uv_scale < 0.0 || self.world_uv_scale > 64.0 {
            return Err(format!("{label}.world_uv_scale must be finite in [0, 64], got {}", self.world_uv_scale));
        }
        if !self.macro_strength.is_finite() || !(0.0..=1.0).contains(&self.macro_strength) {
            return Err(format!("{label}.macro_strength must be finite in [0, 1], got {}", self.macro_strength));
        }
        if !self.macro_hue.is_finite() || !(0.0..=1.0).contains(&self.macro_hue) {
            return Err(format!("{label}.macro_hue must be finite in [0, 1], got {}", self.macro_hue));
        }
        if !self.anti_tiling.is_finite() || !(0.0..=1.0).contains(&self.anti_tiling) {
            return Err(format!("{label}.anti_tiling must be finite in [0, 1], got {}", self.anti_tiling));
        }
        Ok(())
    }
}

/// Complete borrowed scene description passed to [`crate::reference::render_reference`].
#[derive(Clone)]
pub struct RefScene<'a> {
    /// Cell-and-portal world geometry.
    pub world: &'a World,
    /// Optional mesh geometry and instances.
    pub meshes: Option<RefMeshes<'a>>,
    /// Texture layers read for alpha cut-outs and mesh material maps.
    pub textures: RefTextures<'a>,
    /// Mesh material table (entry 0 = no material). Empty falls back to the no-material path.
    pub mesh_materials: &'a [GpuMeshMaterial],
    /// Constant material per cell material id (`0..=255`); `None` falls back to `fallback_material`.
    pub cell_materials: Vec<Option<RefConstMaterial>>,
    /// Override texture sets per cell material id (`0..=255`); an override wins over `cell_materials`.
    pub cell_overrides: Vec<Option<RefCellOverride<'a>>>,
    /// Optional R19 world-UV and macro-variation parameters per cell material id (`0..=255`).
    pub cell_world_uv: Vec<RefCellWorldUv>,
    /// Material used when a hit cell surface has no entry in `cell_materials` or `cell_overrides`.
    pub fallback_material: RefConstMaterial,
    /// Sun and environment lighting.
    pub sky: RefSky,
    /// Explicit analytic lights sampled via NEE.
    pub lights: Vec<RefLight>,
    /// Factor converting legacy triangle emission (`rough_emit` high half, `0..4`) times linear
    /// base colour into emitted radiance in cd/m^2 (`0.0` ignores legacy emission).
    pub legacy_mesh_emission_nits: f32,
    /// cd/m^2 per unit of a mesh material's emissive factor times emissive texel (default `REF_MESH_EMISSIVE_NITS`).
    pub mesh_emission_nits: f32,
    /// When `true`, secondary non-delta bounces suppress surface emission on sampled emitters
    /// (`INST_FLAG_SAMPLED_EMITTER` mesh instances and lit ceiling panels) because those emitters
    /// are explicitly sampled via NEE in `lights` (single-counting parity with GPU physical mode).
    pub exclude_sampled_emitter_emission: bool,
}

impl<'a> RefScene<'a> {
    /// Build a scene around `world` with no meshes, no textures, empty material table, all cell
    /// materials and overrides `None`, black sky, no lights, fallback `Lambert(0.18)`,
    /// `legacy_mesh_emission_nits = 0.0`, and `mesh_emission_nits = REF_MESH_EMISSIVE_NITS`.
    pub fn new(world: &'a World) -> Self {
        Self {
            world,
            meshes: None,
            textures: RefTextures::default(),
            mesh_materials: &[],
            cell_materials: vec![None; 256],
            cell_overrides: vec![None; 256],
            cell_world_uv: vec![RefCellWorldUv::default(); 256],
            fallback_material: RefConstMaterial::lambert(0.18),
            sky: RefSky::default(),
            lights: Vec::new(),
            legacy_mesh_emission_nits: 0.0,
            mesh_emission_nits: REF_MESH_EMISSIVE_NITS,
            exclude_sampled_emitter_emission: false,
        }
    }

    /// Assign constant material `m` to every cell material id `0..=255`.
    pub fn with_all_materials(mut self, m: RefConstMaterial) -> Self {
        self.cell_materials = vec![Some(m); 256];
        self
    }

    /// Validate every field of the scene before rendering.
    pub fn validate(&self) -> Result<(), String> {
        if self.world.is_empty() {
            return Err("world is empty".to_string());
        }
        if self.cell_materials.len() != 256 {
            return Err(format!("cell_materials must have 256 entries, got {}", self.cell_materials.len()));
        }
        if self.cell_overrides.len() != 256 {
            return Err(format!("cell_overrides must have 256 entries, got {}", self.cell_overrides.len()));
        }
        if self.cell_world_uv.len() != 256 {
            return Err(format!("cell_world_uv must have 256 entries, got {}", self.cell_world_uv.len()));
        }
        self.fallback_material.validate("fallback_material")?;
        for (i, mat) in self.cell_materials.iter().enumerate() {
            if let Some(m) = mat {
                m.validate(&format!("cell_materials[{i}]"))?;
            }
        }
        for (i, ov) in self.cell_overrides.iter().enumerate() {
            if let Some(o) = ov {
                o.validate(&format!("cell_overrides[{i}]"))?;
            }
        }
        for (i, wuv) in self.cell_world_uv.iter().enumerate() {
            wuv.validate(&format!("cell_world_uv[{i}]"))?;
        }
        for (i, m) in self.mesh_materials.iter().enumerate() {
            for (c, &v) in m.emissive.iter().enumerate() {
                if !v.is_finite() {
                    return Err(format!("mesh_materials[{i}].emissive[{c}] must be finite, got {v}"));
                }
            }
            for (c, &v) in m.params.iter().enumerate() {
                if !v.is_finite() {
                    return Err(format!("mesh_materials[{i}].params[{c}] must be finite, got {v}"));
                }
            }
        }
        if !self.legacy_mesh_emission_nits.is_finite() || self.legacy_mesh_emission_nits < 0.0 {
            return Err(format!(
                "legacy_mesh_emission_nits must be finite and >= 0, got {}",
                self.legacy_mesh_emission_nits
            ));
        }
        if !self.mesh_emission_nits.is_finite() || self.mesh_emission_nits < 0.0 {
            return Err(format!("mesh_emission_nits must be finite and >= 0, got {}", self.mesh_emission_nits));
        }
        if let Some(sun) = &self.sky.sun {
            sun.validate()?;
        }
        self.sky.environment.validate()?;
        for (i, light) in self.lights.iter().enumerate() {
            light.validate(i, self.world.len())?;
        }
        Ok(())
    }
}
