//! Engine-to-reference scene translation: converts an engine pose (`RefPose`) into a `RefScene`
//! using explicit unit conversions (`EngineUnits`) checked against the engine shaders.

use super::sampling::{cross3, dot3, normalize3};
use super::scene::{
    REF_DEFAULT_LIGHT_REACH, RefCellOverride, RefCellWorldUv, RefConstMaterial, RefEnvironment, RefLight, RefMeshes,
    RefScene, RefSky, RefSun, RefTextures,
};
use crate::atmosphere::{Atmosphere, AtmosphereParams};
use crate::env::GRADIENT_SUN_RADIUS_MAX;
use crate::environment::{
    DIRECT_LIGHT_MIN_Z, PHYSICAL_SUN_RADIUS_MAX, SkyFrameInfo, SunOverride, physical_direct_light, physical_sun_dir,
    physical_sun_lux, physical_sun_radius,
};
use crate::fixtures::Fixture;
use crate::light_profiles::{
    GpuLightProfile, LIGHT_PROFILE_FLAG_SCENE_TINT, LIGHT_PROFILE_FLAG_TWO_SIDED, LightProfile, MAX_LIGHT_PROFILES,
};
use crate::{
    DynamicLightInput, FrameScene, LightShape, LightUnits, PHYSICAL_PRIMARY_RANGE, STYL_TO_NITS,
    dynamic_light_from_emissive, effective_light_reach, light_flux_divisor,
};
use manifold_assets::math::srgb_to_linear;
use manifold_assets::{AssetRegistry, MeshGpuFrame, NO_MESH_TEX};
use manifold_core::consts::CELL_METERS;
use manifold_core::gpu::{GpuCell, unpack_light_src};
use manifold_core::view::Camera;
use manifold_core::world::{CellId, Light, SkyModel, SkySettings, World};
use std::f32::consts::PI;

/// GPU physical primary-ray range (`EnvUniforms.ranges.x` = [`PHYSICAL_PRIMARY_RANGE`] = `160.0` cells).
pub const GPU_PRIMARY_RANGE: f32 = PHYSICAL_PRIMARY_RANGE;

/// Scene cd/m^2 per stylised intensity unit (`STYL_TO_NITS` in `shade_common.wgsl`).
pub const ENGINE_STYL_TO_NITS: f32 = STYL_TO_NITS;

/// Candela per unit of `DynamicLightInput::intensity` times linear colour (`DYN_CD_PER_UNIT` in
/// `light_phys_lights.wgsl`: `pi * 614.4 * (1.15 / 0.65) * 4`).
pub const ENGINE_DYN_CD_PER_UNIT: f32 = 13_659.84;

/// Scene cd/m^2 per unit of glTF material emission (`STYL_TO_NITS` in `shade_common.wgsl`).
pub const ENGINE_MESH_EMISSIVE_NITS: f32 = STYL_TO_NITS;

/// Legacy triangle emission multiplier (`light_mesh.wgsl`: `srgb_to_lin(albedo) * emit_s * 1.35`).
pub const ENGINE_LEGACY_EMIT_SCALE: f32 = 1.35;

/// Dynamic spot-light cosine transition width (`light_lights.wgsl`: `min(spot_cos + 0.12, 0.999)`).
pub const ENGINE_SPOT_BAND: f32 = 0.12;

/// Default vertical inset of a baked ceiling luminaire below the ceiling plane (`BakeConfig::panel_drop`).
const DEFAULT_PANEL_DROP: f32 = 0.02;

/// Exact Rust port of WGSL `hash_u32` (`manifold_core::wgsl::prelude`).
#[inline]
pub(crate) fn wgsl_hash_u32(a: u32, b: u32) -> u32 {
    let bm = b.wrapping_mul(0x85EB_CA6B);
    let mut h = a.wrapping_mul(0x9E37_79B1) ^ bm.rotate_left(13);
    h ^= h >> 16;
    h = h.wrapping_mul(0x7FEB_352D);
    h ^= h >> 15;
    h = h.wrapping_mul(0x846C_A68B);
    h ^ (h >> 16)
}

/// Exact Rust port of WGSL `hash_f32` (`manifold_core::wgsl::prelude`).
#[inline]
pub(crate) fn wgsl_hash_f32(a: u32, b: u32) -> f32 {
    (wgsl_hash_u32(a, b) >> 8) as f32 / 16_777_216.0
}

/// Exact Rust port of WGSL `light_flicker_level` (`light_decl.wgsl`).
pub fn light_flicker_level(light: Light, cell_id: CellId, time_secs: f32) -> f32 {
    match light {
        Light::On => 1.0,
        Light::Flicker => {
            let tick = if time_secs.is_finite() { (time_secs * 22.0).floor().max(0.0) as u32 } else { 0 };
            let h = wgsl_hash_f32(cell_id.wrapping_mul(31).wrapping_add(7), tick);
            let slow = 0.75 + 0.25 * (time_secs * 7.3 + cell_id as f32).sin();
            if h > 0.24 { slow } else { 0.12 }
        }
        Light::None | Light::Dead => 0.0,
    }
}

/// Explicit engine-to-reference unit conversions and scene photometric tables.
#[derive(Clone, Debug, PartialEq)]
pub struct EngineUnits {
    /// cd/m^2 per unit of legacy triangle emission (`rough_emit` `0..4`) times linear base colour.
    /// Default: `ENGINE_LEGACY_EMIT_SCALE * ENGINE_STYL_TO_NITS` (`829.44`).
    pub legacy_mesh_emission_nits: f32,
    /// cd/m^2 per unit of material-table emission (factor times emissive texel).
    /// Default: `ENGINE_MESH_EMISSIVE_NITS` (`614.4`).
    pub mesh_emission_nits: f32,
    /// `custom_pbr_emissive.rgb` times the pose's linear light colour -> cd/m^2.
    /// Default: `ENGINE_STYL_TO_NITS` (`614.4`).
    pub override_emission_nits: f32,
    /// `DynamicLightInput::intensity` times linear colour -> candela.
    /// Default: `ENGINE_DYN_CD_PER_UNIT` (`13_659.84`).
    pub dynamic_light_candela: f32,
    /// Spot inner cone cosine offset: `cos_inner = min(spot_cos + spot_inner_offset, 0.999)`.
    /// Default: `ENGINE_SPOT_BAND` (`0.12`).
    pub spot_inner_offset: f32,
    /// Caller-vouched constant materials for procedural cell material ids (`256` entries; default all `None`).
    pub cell_constants: Vec<Option<RefConstMaterial>>,
    /// Photometric luminaire profile table matching [`crate::Renderer::upload_light_profiles`]
    /// (empty uses [`LightProfile::default()`] with scene tint for all slots).
    pub light_profiles: Vec<LightProfile>,
}

impl Default for EngineUnits {
    fn default() -> Self {
        Self {
            legacy_mesh_emission_nits: ENGINE_LEGACY_EMIT_SCALE * ENGINE_STYL_TO_NITS,
            mesh_emission_nits: ENGINE_MESH_EMISSIVE_NITS,
            override_emission_nits: ENGINE_STYL_TO_NITS,
            dynamic_light_candela: ENGINE_DYN_CD_PER_UNIT,
            spot_inner_offset: ENGINE_SPOT_BAND,
            cell_constants: vec![None; 256],
            light_profiles: Vec::new(),
        }
    }
}

/// Complete engine pose shared by the GPU comparison renderer and the CPU reference translator.
#[derive(Clone)]
pub struct RefPose<'a> {
    pub world: &'a World,
    /// Packed GPU cells (including the light bake; used by the GPU side and luminaire profile lookup).
    pub cells: &'a [GpuCell],
    pub meshes: Option<&'a MeshGpuFrame>,
    pub registry: &'a AssetRegistry,
    pub camera: Camera,
    pub sky: SkySettings,
    pub dynamic_lights: &'a [DynamicLightInput],
    /// sRGB-encoded level light colour (`FrameScene::light_color`), decoded with `pow(2.2)` for override emission.
    pub light_color: [f32; 3],
    /// Fixed simulation time in seconds for GPU frames and sky capture.
    pub time_secs: f32,
}

impl<'a> RefPose<'a> {
    /// Borrow an R2a regression [`Fixture`] as a [`RefPose`].
    pub fn from_fixture(f: &'a Fixture) -> Self {
        Self {
            world: &f.world,
            cells: &f.gpu_cells,
            meshes: Some(&f.meshes),
            registry: &f.registry,
            camera: f.camera,
            sky: f.sky,
            dynamic_lights: &f.dynamic_lights,
            light_color: f.light_color,
            time_secs: f.time_secs,
        }
    }

    /// Borrow a standalone world with no meshes, empty registry, and `FrameScene::default().light_color`.
    pub fn from_world(world: &'a World, cells: &'a [GpuCell], registry: &'a AssetRegistry, camera: Camera) -> Self {
        Self {
            world,
            cells,
            meshes: None,
            registry,
            camera,
            sky: world.meta.sky,
            dynamic_lights: &[],
            light_color: FrameScene::default().light_color,
            time_secs: 0.0,
        }
    }
}

/// Result of translating a [`RefPose`] into a [`RefScene`].
pub struct Translated<'a> {
    pub scene: RefScene<'a>,
    /// Lit cells (`Light::On` or `Light::Flicker`) not translated into emitters (`0` after R74d).
    pub luminaires_ignored: usize,
    /// Dynamic lights skipped by GPU-matching validity rules.
    pub dynamic_lights_skipped: usize,
    pub warnings: Vec<String>,
}

fn srgb_pow22(c: [f32; 3]) -> [f32; 3] {
    [c[0].max(0.0).powf(2.2), c[1].max(0.0).powf(2.2), c[2].max(0.0).powf(2.2)]
}

fn sanitize_sun_dir(dir: [f32; 3]) -> [f32; 3] {
    // Matches `env.rs::sanitize_sun_dir`: non-finite falls back to default sun_dir, zero becomes +Z.
    let d = if dir.iter().all(|v| v.is_finite()) { dir } else { SkySettings::default().sun_dir };
    let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    if len <= 1.0e-12 || !len.is_finite() { [0.0, 0.0, 1.0] } else { [d[0] / len, d[1] / len, d[2] / len] }
}

fn build_gpu_light_profiles(profiles: &[LightProfile]) -> [GpuLightProfile; MAX_LIGHT_PROFILES] {
    let def = LightProfile::default();
    let mut table = [GpuLightProfile::from_profile(&def, true); MAX_LIGHT_PROFILES];
    for (i, p) in profiles.iter().take(MAX_LIGHT_PROFILES).enumerate() {
        let scene_tint = i == 0 && *p == def;
        table[i] = GpuLightProfile::from_profile(p, scene_tint);
    }
    table
}

/// Construct a [`RefSun`] directly from the GPU's [`SkyFrameInfo`] (`Renderer::last_sky_frame()`),
/// covering `SkyModel::Gradient`, `SkyModel::Physical` (atmospheric transmittance), and
/// `SkyModel::Map` (extracted HDRI sun).
pub fn ref_sun_from_sky_frame(info: &SkyFrameInfo) -> Option<RefSun> {
    if !info.sun_lux.is_finite() || info.sun_lux <= 0.0 {
        return None;
    }
    if !info.sun_dir.iter().all(|v| v.is_finite()) || !info.sun_radiance.iter().all(|v| v.is_finite() && *v >= 0.0) {
        return None;
    }
    let len =
        (info.sun_dir[0] * info.sun_dir[0] + info.sun_dir[1] * info.sun_dir[1] + info.sun_dir[2] * info.sun_dir[2])
            .sqrt();
    if !len.is_finite() || len <= 1.0e-12 {
        return None;
    }
    let dir_root = [info.sun_dir[0] / len, info.sun_dir[1] / len, info.sun_dir[2] / len];
    if dir_root[2] <= DIRECT_LIGHT_MIN_Z {
        return None;
    }
    let r = if info.sun_radius.is_finite() && info.sun_radius > 0.0 {
        info.sun_radius.clamp(1.0e-4, GRADIENT_SUN_RADIUS_MAX)
    } else {
        SkySettings::default().sun_angular_radius
    };
    if info.sun_radiance == [0.0; 3] {
        return None;
    }
    Some(RefSun { dir_root, angular_radius: r, radiance: info.sun_radiance })
}

/// Translate [`SkySettings`] into an analytic [`RefSun`]: the direct light the renderer writes for
/// the same settings. For `SkyModel::Gradient` that is `env.rs::sun_block`; for
/// `SkyModel::Physical` it is `Atmosphere::sun`, with the moon (`SkySettings::moon`) in the slot
/// once the sun gives none (no light left, or the sun no higher than `z = 0.01`), through the
/// renderer's own [`crate::environment::physical_direct_light`] and its input rules (a zero or
/// non-finite `sun_dir` is the default direction, a negative or non-finite lux the default lux,
/// the radius is clamped to `1e-4..=0.2` and a non-finite one is the real sun's). The light is
/// then dimmed by the cloud in front of it (`SkySettings::clouds`, `shade_sun`).
///
/// Returns `None` when `!sky.enabled` or when nothing lights the scene: lux `0`, a direct light
/// (sun or moon) at or below `z = 0.01` (the light shaders drop it, as does the renderer's
/// uniform in [`ref_sun_from_sky_frame`]), or a cloud that hides it entirely. With
/// `SkyModel::Gradient` a non-finite or `<= 0` angular radius is
/// `SkySettings::default().sun_angular_radius` and the radius is clamped to `1e-4..=0.5`, as
/// `env.rs::sun_block` does.
pub fn ref_sun_from_settings(sky: &SkySettings) -> Option<RefSun> {
    if !sky.enabled {
        return None;
    }
    let def = SkySettings::default();
    let sun = if sky.model == SkyModel::Physical {
        let atm = Atmosphere::new(AtmosphereParams::from_sky(sky));
        let (dir, _) = physical_sun_dir(sky.sun_dir);
        let lux = physical_sun_lux(sky.sun_illuminance_lux);
        let radius = physical_sun_radius(sky.sun_angular_radius);
        match physical_direct_light(&atm, &sky.moon, dir, lux, radius) {
            SunOverride::Given { dir, radiance, radius, .. } => {
                RefSun { dir_root: dir, angular_radius: radius, radiance }
            }
            _ => return None,
        }
    } else {
        let dir = sanitize_sun_dir(sky.sun_dir);
        let r = if sky.sun_angular_radius.is_finite() && sky.sun_angular_radius > 0.0 {
            sky.sun_angular_radius.clamp(1.0e-4, GRADIENT_SUN_RADIUS_MAX)
        } else {
            def.sun_angular_radius
        };
        let col_srgb = if sky.sun_color.iter().all(|v| v.is_finite()) { sky.sun_color } else { def.sun_color };
        let lin = srgb_pow22(col_srgb);
        RefSun::from_illuminance(dir, r, physical_sun_lux(sky.sun_illuminance_lux), lin)
    };
    if sun.dir_root[2] <= DIRECT_LIGHT_MIN_Z
        || sun.radiance == [0.0; 3]
        || !sun.radiance.iter().all(|v| v.is_finite() && *v >= 0.0)
    {
        return None;
    }
    // A cloud in front of the direct light dims it, the disc and the lux alike.
    let shade = crate::clouds::light_shade(&sky.clouds, sun.dir_root);
    if shade < 1.0 {
        if shade <= 0.0 {
            return None;
        }
        return Some(RefSun { radiance: sun.radiance.map(|v| v * shade), ..sun });
    }
    Some(sun)
}

/// Borrow the mesh texture layers from an [`AssetRegistry`] as [`RefTextures`].
pub fn ref_textures_from_registry(reg: &AssetRegistry) -> RefTextures<'_> {
    RefTextures {
        small: reg.mesh_textures.iter().map(AsRef::as_ref).collect(),
        large: reg.large_mesh_textures.iter().map(AsRef::as_ref).collect(),
        huge: reg.huge_mesh_textures.iter().map(AsRef::as_ref).collect(),
    }
}

/// Extract the 256-entry R19 world-UV and macro-variation table from an [`AssetRegistry`].
pub fn ref_world_uv_from_registry(reg: &AssetRegistry) -> Vec<RefCellWorldUv> {
    let p2 = crate::surface_params::params2(reg);
    p2.iter()
        .map(|v| {
            let (macro_strength, macro_hue) = crate::surface_params::unpack_macro(v[1]);
            let (anti_tiling, triplanar) = crate::surface_params::unpack_tiling(v[2]);
            RefCellWorldUv { world_uv_scale: v[0], macro_strength, macro_hue, anti_tiling, triplanar }
        })
        .collect()
}

/// Translate the registry's custom PBR cell material overrides into a 256-entry [`RefCellOverride`] table.
pub fn ref_overrides_from_registry<'r>(
    reg: &'r AssetRegistry,
    light_color: [f32; 3],
    units: &EngineUnits,
    warnings: &mut Vec<String>,
) -> Vec<Option<RefCellOverride<'r>>> {
    let pyz = crate::surface_params::params_yz(reg);
    let light_lin = srgb_pow22(light_color);
    let mut out = vec![None; 256];

    for (id, slot_out) in out.iter_mut().enumerate() {
        let base = reg.custom_pbr_slots[id];
        if base == NO_MESH_TEX {
            continue;
        }
        let Some((albedo, normal, orm, _class_side)) = reg.custom_pbr_layer_slices(base) else {
            warnings.push(format!("material override id {id}: layer word 0x{base:08X} out of range"));
            continue;
        };
        let px_count = albedo.len() / 4;
        let side = (px_count as f64).sqrt().round() as u32;
        let expected = (side as usize).saturating_mul(side as usize).saturating_mul(4);
        if side == 0
            || !side.is_power_of_two()
            || albedo.len() != expected
            || normal.len() != expected
            || orm.len() != expected
        {
            warnings.push(format!(
                "material override id {id}: invalid layer lengths ({}, {}, {})",
                albedo.len(),
                normal.len(),
                orm.len()
            ));
            continue;
        }
        let world_uv = reg.custom_pbr_layout[id].world_uv;
        let raw_scale = reg.custom_pbr_scale[id];
        let max_scale = if world_uv { 64.0 } else { 1.0 };
        let scale = if raw_scale.is_finite() && raw_scale > 0.0 && raw_scale <= max_scale { raw_scale } else { 1.0 };
        let ce = reg.custom_pbr_emissive[id];
        let emission = if ce[3] > 0.5 && ce.iter().all(|v| v.is_finite()) {
            [
                ce[0].max(0.0) * light_lin[0] * units.override_emission_nits,
                ce[1].max(0.0) * light_lin[1] * units.override_emission_nits,
                ce[2].max(0.0) * light_lin[2] * units.override_emission_nits,
            ]
        } else {
            [0.0; 3]
        };
        // `params.y` is 0 = DirectX (default), 1 = OpenGL; `params.z` is 0 = standard, 1 = upright.
        let normal_y_down = pyz[id][0] < 0.5;
        let upright = pyz[id][1] > 0.5;
        *slot_out = Some(RefCellOverride { albedo, normal, orm, side, scale, emission, normal_y_down, upright });
    }
    out
}

/// Translate lit ceiling luminaires (`Light::On`, `Light::Flicker`) into physical [`RefLight::Rect`]
/// emitters using [`EngineUnits::light_profiles`], honoring `GpuCell::light_src` bit packing
/// (bits `0..15` cell id, bits `16..31` profile index) and [`light_flicker_level`] at `pose.time_secs`.
pub fn ref_lights_from_luminaires(pose: &RefPose<'_>, units: &EngineUnits) -> Vec<RefLight> {
    let profiles = build_gpu_light_profiles(&units.light_profiles);
    let light_lin = srgb_pow22(pose.light_color);
    let mut out = Vec::new();

    for cid in 0..pose.world.len() as CellId {
        let cell = pose.world.cell(cid);
        if !cell.light.lit() {
            continue;
        }
        let flick = light_flicker_level(cell.light, cid, pose.time_secs);
        if !flick.is_finite() || flick <= 0.001 {
            continue;
        }

        // Recover profile id and baked centre from `GpuCell::light_src` (masking bits 0..15 / 16..31)
        // when packed cells are available; fall back to `Cell::light_profile` and default panel drop.
        let mut prof_id = cell.light_profile;
        let mut centre = [0.5, 0.5, cell.ceil.at(0.5, 0.5) - DEFAULT_PANEL_DROP];
        if let Some(gc) = pose.cells.get(cid as usize) {
            for k in 0..gc.light_src.len() {
                if let Some((src, pid)) = unpack_light_src(gc.light_src[k])
                    && src == cid
                {
                    prof_id = pid;
                    let lp = gc.lights[k];
                    if lp[0].is_finite() && lp[1].is_finite() && lp[2].is_finite() {
                        centre = [lp[0], lp[1], lp[2]];
                    }
                    break;
                }
            }
        }

        let prof = profiles[(prof_id as usize).min(MAX_LIGHT_PROFILES - 1)];
        let scene_tint = (prof.flags[0] & LIGHT_PROFILE_FLAG_SCENE_TINT) != 0;
        let tint = if scene_tint { light_lin } else { [1.0; 3] };
        let radiance = [
            (prof.radiance_lumens[0] * tint[0] * flick).max(0.0),
            (prof.radiance_lumens[1] * tint[1] * flick).max(0.0),
            (prof.radiance_lumens[2] * tint[2] * flick).max(0.0),
        ];
        if radiance == [0.0; 3] || !radiance.iter().all(|v| v.is_finite()) {
            continue;
        }

        let w = prof.geom[0];
        let h = prof.geom[1];
        // Front normal `normalize(half_u x half_v) = [0, 0, -1]` (facing down into the cell).
        let half_u = [w * 0.5, 0.0, 0.0];
        let half_v = [0.0, -h * 0.5, 0.0];
        let two_sided = (prof.flags[0] & LIGHT_PROFILE_FLAG_TWO_SIDED) != 0;
        let half_diag = (0.5 * w).hypot(0.5 * h);

        out.push(RefLight::Rect {
            cell: cid,
            centre,
            half_u,
            half_v,
            radiance,
            two_sided,
            visible: true,
            reach: REF_DEFAULT_LIGHT_REACH.max(half_diag + 0.01),
        });
    }
    out
}

fn norm3_opt(v: [f32; 3]) -> Option<[f32; 3]> {
    if !v.iter().all(|c| c.is_finite()) {
        return None;
    }
    let len = dot3(v, v).sqrt();
    if !len.is_finite() || len <= 1.0e-6 { None } else { Some([v[0] / len, v[1] / len, v[2] / len]) }
}

fn translate_one_dynamic(
    world: &World,
    dl: &DynamicLightInput,
    units: &EngineUnits,
    profiles: &[GpuLightProfile; MAX_LIGHT_PROFILES],
) -> Result<RefLight, String> {
    let all_finite = dl.pos.iter().all(|v| v.is_finite())
        && dl.color.iter().all(|v| v.is_finite())
        && dl.spot_dir.iter().all(|v| v.is_finite())
        && dl.axis_u.iter().all(|v| v.is_finite())
        && dl.axis_v.iter().all(|v| v.is_finite())
        && dl.half_size.iter().all(|v| v.is_finite())
        && dl.intensity.is_finite()
        && dl.radius.is_finite()
        && dl.spot_cos.is_finite();
    if !all_finite {
        return Err("non-finite".to_string());
    }
    if (dl.cell as usize) >= world.len() {
        return Err(format!("cell {} out of range", dl.cell));
    }
    if dl.intensity <= 1.0e-4 {
        return Err(format!("intensity {}", dl.intensity));
    }
    let eff_reach = effective_light_reach(dl);
    if eff_reach <= 0.0 {
        return Err(format!("radius {}", dl.radius));
    }

    let mut candela = match dl.units {
        LightUnits::Stylised => [
            srgb_to_linear(dl.color[0].max(0.0)) * dl.intensity * units.dynamic_light_candela,
            srgb_to_linear(dl.color[1].max(0.0)) * dl.intensity * units.dynamic_light_candela,
            srgb_to_linear(dl.color[2].max(0.0)) * dl.intensity * units.dynamic_light_candela,
        ],
        LightUnits::Candela => [
            dl.color[0].max(0.0) * dl.intensity,
            dl.color[1].max(0.0) * dl.intensity,
            dl.color[2].max(0.0) * dl.intensity,
        ],
        LightUnits::Lumens => {
            let div = light_flux_divisor(dl.shape, dl.two_sided);
            [
                dl.color[0].max(0.0) * dl.intensity / div,
                dl.color[1].max(0.0) * dl.intensity / div,
                dl.color[2].max(0.0) * dl.intensity / div,
            ]
        }
    };

    let mut spot_cos = dl.spot_cos;
    if dl.profile_id != 0 {
        let prof = profiles[(dl.profile_id as usize).min(MAX_LIGHT_PROFILES - 1)];
        candela = [
            candela[0] * prof.color_cd[0],
            candela[1] * prof.color_cd[1],
            candela[2] * prof.color_cd[2],
        ];
        if spot_cos <= 0.01 {
            spot_cos = prof.geom[2];
        }
    }

    let point_or_spot = || -> RefLight {
        if let Some(dir) = norm3_opt(dl.spot_dir)
            && spot_cos > 0.01
        {
            let cos_inner = (spot_cos + units.spot_inner_offset).min(0.999);
            let cos_outer = spot_cos.min(0.998).min(cos_inner - 1.0e-4);
            RefLight::Spot {
                cell: dl.cell,
                pos: dl.pos,
                dir,
                intensity: candela,
                cos_inner,
                cos_outer,
                reach: eff_reach,
            }
        } else {
            RefLight::Point { cell: dl.cell, pos: dl.pos, intensity: candela, reach: eff_reach }
        }
    };

    match dl.shape {
        LightShape::Point => Ok(point_or_spot()),
        LightShape::Sphere => {
            let r = dl.half_size[0].max(0.0);
            if r <= 1.0e-4 {
                return Ok(point_or_spot());
            }
            let r_m = r * CELL_METERS;
            let proj_area_m2 = PI * r_m * r_m;
            let inv = 1.0 / proj_area_m2;
            Ok(RefLight::Sphere {
                cell: dl.cell,
                centre: dl.pos,
                radius: r,
                radiance: [candela[0] * inv, candela[1] * inv, candela[2] * inv],
                visible: false,
                reach: eff_reach.max(r + 0.01),
            })
        }
        LightShape::Rect => {
            let hw = dl.half_size[0].max(0.0);
            let hh = dl.half_size[1].max(0.0);
            if hw <= 1.0e-4 || hh <= 1.0e-4 {
                return Ok(point_or_spot());
            }
            let n = norm3_opt(dl.spot_dir).unwrap_or([0.0, 0.0, -1.0]);
            let u = norm3_opt(dl.axis_u)
                .and_then(|raw| {
                    let d = dot3(raw, n);
                    norm3_opt([raw[0] - n[0] * d, raw[1] - n[1] * d, raw[2] - n[2] * d])
                })
                .unwrap_or_else(|| {
                    let up = if n[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
                    norm3_opt(cross3(up, n)).unwrap_or([1.0, 0.0, 0.0])
                });
            let mut v = norm3_opt(dl.axis_v)
                .and_then(|raw| {
                    let dn = dot3(raw, n);
                    let du = dot3(raw, u);
                    norm3_opt([
                        raw[0] - n[0] * dn - u[0] * du,
                        raw[1] - n[1] * dn - u[1] * du,
                        raw[2] - n[2] * dn - u[2] * du,
                    ])
                })
                .unwrap_or_else(|| normalize3(cross3(n, u)));
            // Keep `normalize(half_u x half_v) == n` so one-sided emission faces `spot_dir`.
            if dot3(cross3(u, v), n) < 0.0 {
                v = [-v[0], -v[1], -v[2]];
            }
            let area_m2 = (2.0 * hw * CELL_METERS) * (2.0 * hh * CELL_METERS);
            let inv = 1.0 / area_m2;
            let half_u = [u[0] * hw, u[1] * hw, u[2] * hw];
            let half_v = [v[0] * hh, v[1] * hh, v[2] * hh];
            let half_diag = hw.hypot(hh);
            Ok(RefLight::Rect {
                cell: dl.cell,
                centre: dl.pos,
                half_u,
                half_v,
                radiance: [candela[0] * inv, candela[1] * inv, candela[2] * inv],
                two_sided: dl.two_sided,
                visible: false,
                reach: eff_reach.max(half_diag + 0.01),
            })
        }
        LightShape::Disc => {
            let r = dl.half_size[0].max(0.0);
            if r <= 1.0e-4 {
                return Ok(point_or_spot());
            }
            let n = norm3_opt(dl.spot_dir).unwrap_or([0.0, 0.0, -1.0]);
            let r_m = r * CELL_METERS;
            let area_m2 = PI * r_m * r_m;
            let inv = 1.0 / area_m2;
            Ok(RefLight::Disc {
                cell: dl.cell,
                centre: dl.pos,
                normal: n,
                radius: r,
                radiance: [candela[0] * inv, candela[1] * inv, candela[2] * inv],
                two_sided: dl.two_sided,
                visible: false,
                reach: eff_reach.max(r + 0.01),
            })
        }
    }
}

/// Translate [`DynamicLightInput`] entries across all R33a shapes (`Point`, `Sphere`, `Rect`, `Disc`),
/// units (`Stylised`, `Candela`, `Lumens`), `two_sided`, `casts_shadow`, tangent axes, and
/// intensity-derived reach into physical [`RefLight`]s (and count skipped entries).
pub fn ref_lights_from_dynamic(
    world: &World,
    lights: &[DynamicLightInput],
    units: &EngineUnits,
    warnings: &mut Vec<String>,
) -> (Vec<RefLight>, usize) {
    let profiles = build_gpu_light_profiles(&units.light_profiles);
    let mut out = Vec::new();
    let mut skipped_notes = Vec::new();
    let mut unshadowed_count = 0usize;

    for (idx, dl) in lights.iter().enumerate() {
        match translate_one_dynamic(world, dl, units, &profiles) {
            Ok(light) => {
                if !dl.casts_shadow {
                    unshadowed_count += 1;
                }
                out.push(light);
            }
            Err(reason) => {
                skipped_notes.push(format!("#{idx}({reason})"));
            }
        }
    }

    let skipped = skipped_notes.len();
    if skipped > 0 {
        warnings.push(format!("skipped {skipped} dynamic light(s): {}", skipped_notes.join(", ")));
    }
    if unshadowed_count > 0 {
        warnings.push(format!(
            "{unshadowed_count} dynamic light(s) have `casts_shadow = false` on the GPU but cast physical shadows in the reference"
        ));
    }

    (out, skipped)
}

/// Translate R35 fitted emissive mesh area lights (`frame.emissive_lights`) into invisible
/// [`RefLight`] NEE emitters (`visible: false`; camera and delta bounces see the mesh geometry
/// directly, while non-delta secondary bounces exclude `INST_FLAG_SAMPLED_EMITTER` emission so
/// each emissive mesh is counted once).
pub fn ref_lights_from_emissive_meshes(
    world: &World,
    frame: &MeshGpuFrame,
    units: &EngineUnits,
    warnings: &mut Vec<String>,
) -> Vec<RefLight> {
    if frame.emissive_lights.is_empty() {
        return Vec::new();
    }
    let profiles = build_gpu_light_profiles(&units.light_profiles);
    let mut out = Vec::with_capacity(frame.emissive_lights.len());
    for (idx, em) in frame.emissive_lights.iter().enumerate() {
        let dl = dynamic_light_from_emissive(em);
        match translate_one_dynamic(world, &dl, units, &profiles) {
            Ok(light) => out.push(light),
            Err(reason) => warnings.push(format!("skipped emissive mesh light #{idx}({reason})")),
        }
    }
    out
}

/// Translate an engine [`RefPose`] into a validated [`RefScene`] with diagnostics.
pub fn ref_scene_from_pose<'a>(
    pose: &RefPose<'a>,
    environment: RefEnvironment,
    units: &EngineUnits,
) -> Result<Translated<'a>, String> {
    ref_scene_from_pose_with_sun(pose, environment, None, units)
}

/// Translate an engine [`RefPose`] into a validated [`RefScene`], using an explicit `sun_override`
/// (for example from [`ref_sun_from_sky_frame`] after [`crate::Renderer::last_sky_frame`]) when
/// provided, or [`ref_sun_from_settings`] otherwise.
pub fn ref_scene_from_pose_with_sun<'a>(
    pose: &RefPose<'a>,
    environment: RefEnvironment,
    sun_override: Option<RefSun>,
    units: &EngineUnits,
) -> Result<Translated<'a>, String> {
    if units.cell_constants.len() != 256 {
        return Err(format!("units.cell_constants must have 256 entries, got {}", units.cell_constants.len()));
    }

    let mut warnings = Vec::new();
    if sun_override.is_none() && pose.sky.enabled && physical_sun_lux(pose.sky.sun_illuminance_lux) > 0.0 {
        let dir = sanitize_sun_dir(pose.sky.sun_dir);
        if dir[2] > 0.0 {
            // The renderer clamps or replaces an out-of-range radius, and so does the reference sun.
            let r = pose.sky.sun_angular_radius;
            let (used, max) = if pose.sky.model == SkyModel::Physical {
                (physical_sun_radius(r), PHYSICAL_SUN_RADIUS_MAX)
            } else if r.is_finite() && r > 0.0 {
                (r.clamp(1.0e-4, GRADIENT_SUN_RADIUS_MAX), GRADIENT_SUN_RADIUS_MAX)
            } else {
                (SkySettings::default().sun_angular_radius, GRADIENT_SUN_RADIUS_MAX)
            };
            if used != r {
                warnings.push(format!(
                    "sky.sun_angular_radius {r} replaced with {used} (the renderer uses 1e-4..={max}, and the real sun's {} when it is not finite)",
                    SkySettings::default().sun_angular_radius
                ));
            }
        }
    }

    let sun = sun_override.or_else(|| ref_sun_from_settings(&pose.sky));
    let textures = ref_textures_from_registry(pose.registry);
    let cell_overrides = ref_overrides_from_registry(pose.registry, pose.light_color, units, &mut warnings);
    let cell_world_uv = ref_world_uv_from_registry(pose.registry);

    let (mut lights, dynamic_lights_skipped) =
        ref_lights_from_dynamic(pose.world, pose.dynamic_lights, units, &mut warnings);
    lights.extend(ref_lights_from_luminaires(pose, units));
    if let Some(frame) = pose.meshes {
        lights.extend(ref_lights_from_emissive_meshes(pose.world, frame, units, &mut warnings));
    }

    let mut scene = RefScene::new(pose.world);
    scene.meshes = pose.meshes.map(RefMeshes::from_frame);
    scene.textures = textures;
    scene.mesh_materials = &pose.registry.mesh_materials;
    scene.cell_materials = units.cell_constants.clone();
    scene.cell_overrides = cell_overrides;
    scene.cell_world_uv = cell_world_uv;
    scene.sky = RefSky { sun, environment };
    scene.lights = lights;
    scene.legacy_mesh_emission_nits = units.legacy_mesh_emission_nits;
    scene.mesh_emission_nits = units.mesh_emission_nits;
    scene.exclude_sampled_emitter_emission = true;

    scene.validate()?;
    Ok(Translated { scene, luminaires_ignored: 0, dynamic_lights_skipped, warnings })
}
