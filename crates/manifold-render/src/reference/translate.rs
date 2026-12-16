//! Engine-to-reference scene translation: converts an engine pose (`RefPose`) into a `RefScene`
//! using explicit unit conversions (`EngineUnits`) checked against the engine shaders.

use super::scene::{
    REF_DEFAULT_LIGHT_REACH, RefCellOverride, RefConstMaterial, RefEnvironment, RefLight, RefMeshes, RefScene, RefSky,
    RefSun, RefTextures,
};
use crate::fixtures::Fixture;
use crate::{DynamicLightInput, FrameScene, LightUnits, STYL_TO_NITS, effective_light_reach, light_flux_divisor};
use manifold_assets::math::srgb_to_linear;
use manifold_assets::{AssetRegistry, MeshGpuFrame, NO_MESH_TEX};
use manifold_core::gpu::GpuCell;
use manifold_core::view::Camera;
use manifold_core::world::{SkySettings, World};

/// GPU primary-ray range at S0T (`gbuffer.wgsl` `t_max`).
pub const GPU_PRIMARY_RANGE: f32 = 60.0;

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

/// Explicit engine-to-reference unit conversions.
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
        }
    }
}

/// Complete engine pose shared by the GPU comparison renderer and the CPU reference translator.
#[derive(Clone)]
pub struct RefPose<'a> {
    pub world: &'a World,
    /// Packed GPU cells (including the light bake; used by the GPU side only).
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
    /// Lit cells (`Light::On` or `Light::Flicker`) not translated as emitters yet.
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

/// Translate [`SkySettings`] into an analytic [`RefSun`] matching `env.rs::sun_block`.
///
/// Returns `None` when `!sky.enabled`, the sun direction is on or below the horizon (`z <= 0`), or
/// `sun_illuminance_lux` is non-finite or `<= 0`. A non-finite or `<= 0` angular radius falls back
/// to `SkySettings::default().sun_angular_radius` (as `env.rs::sun_block` does).
pub fn ref_sun_from_settings(sky: &SkySettings) -> Option<RefSun> {
    if !sky.enabled {
        return None;
    }
    let dir = sanitize_sun_dir(sky.sun_dir);
    if dir[2] <= 0.0 || !sky.sun_illuminance_lux.is_finite() || sky.sun_illuminance_lux <= 0.0 {
        return None;
    }
    let def = SkySettings::default();
    let r = if sky.sun_angular_radius.is_finite() && sky.sun_angular_radius > 0.0 {
        sky.sun_angular_radius
    } else {
        def.sun_angular_radius
    };
    let col_srgb = if sky.sun_color.iter().all(|v| v.is_finite()) { sky.sun_color } else { def.sun_color };
    let lin = srgb_pow22(col_srgb);
    Some(RefSun::from_illuminance(dir, r, sky.sun_illuminance_lux, lin))
}

/// Borrow the mesh texture layers from an [`AssetRegistry`] as [`RefTextures`].
pub fn ref_textures_from_registry(reg: &AssetRegistry) -> RefTextures<'_> {
    RefTextures {
        small: reg.mesh_textures.iter().map(AsRef::as_ref).collect(),
        large: reg.large_mesh_textures.iter().map(AsRef::as_ref).collect(),
        huge: reg.huge_mesh_textures.iter().map(AsRef::as_ref).collect(),
    }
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
        let b = base as usize;
        if b.checked_add(2).is_none_or(|end| end >= reg.custom_pbr_layers.len()) {
            warnings.push(format!(
                "material override id {id}: base layer {base} exceeds custom_pbr_layers length {}",
                reg.custom_pbr_layers.len()
            ));
            continue;
        }
        let albedo = reg.custom_pbr_layers[b].as_slice();
        let normal = reg.custom_pbr_layers[b + 1].as_slice();
        let orm = reg.custom_pbr_layers[b + 2].as_slice();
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
        let raw_scale = reg.custom_pbr_scale[id];
        let scale = if raw_scale.is_finite() && raw_scale > 0.0 && raw_scale <= 1.0 { raw_scale } else { 1.0 };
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

/// Translate [`DynamicLightInput`] entries into physical [`RefLight`]s (and count skipped entries).
pub fn ref_lights_from_dynamic(
    world: &World,
    lights: &[DynamicLightInput],
    units: &EngineUnits,
    warnings: &mut Vec<String>,
) -> (Vec<RefLight>, usize) {
    let mut out = Vec::new();
    let mut skipped_notes = Vec::new();

    for (idx, dl) in lights.iter().enumerate() {
        let all_finite = dl.pos.iter().all(|v| v.is_finite())
            && dl.color.iter().all(|v| v.is_finite())
            && dl.spot_dir.iter().all(|v| v.is_finite())
            && dl.intensity.is_finite()
            && dl.radius.is_finite()
            && dl.spot_cos.is_finite();
        if !all_finite {
            skipped_notes.push(format!("#{idx}(non-finite)"));
            continue;
        }
        if (dl.cell as usize) >= world.len() {
            skipped_notes.push(format!("#{idx}(cell {} out of range)", dl.cell));
            continue;
        }
        if dl.intensity <= 1.0e-4 {
            skipped_notes.push(format!("#{idx}(intensity {})", dl.intensity));
            continue;
        }
        let eff_reach = effective_light_reach(dl);
        if eff_reach <= 0.0 {
            skipped_notes.push(format!("#{idx}(radius {})", dl.radius));
            continue;
        }

        let candela = match dl.units {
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

        let dlen =
            (dl.spot_dir[0] * dl.spot_dir[0] + dl.spot_dir[1] * dl.spot_dir[1] + dl.spot_dir[2] * dl.spot_dir[2])
                .sqrt();
        if dlen > 1.0e-6 && dl.spot_cos > 0.01 {
            let dir = [dl.spot_dir[0] / dlen, dl.spot_dir[1] / dlen, dl.spot_dir[2] / dlen];
            let cos_inner = (dl.spot_cos + units.spot_inner_offset).min(0.999);
            let cos_outer = dl.spot_cos.min(0.998).min(cos_inner - 1.0e-4);
            out.push(RefLight::Spot {
                cell: dl.cell,
                pos: dl.pos,
                dir,
                intensity: candela,
                cos_inner,
                cos_outer,
                reach: REF_DEFAULT_LIGHT_REACH,
            });
        } else {
            out.push(RefLight::Point {
                cell: dl.cell,
                pos: dl.pos,
                intensity: candela,
                reach: REF_DEFAULT_LIGHT_REACH,
            });
        }
    }

    let skipped = skipped_notes.len();
    if skipped > 0 {
        warnings.push(format!("skipped {skipped} dynamic light(s): {}", skipped_notes.join(", ")));
    }
    if !out.is_empty() {
        warnings.push(
            "dynamic lights are unwindowed and shadowed in the reference, whereas the GPU windows them at `radius`, \
             unfolds within 1..=3 sight portals, floors distance at MIN_LIGHT_DIST_M, and does not shadow them \
             (compare regions well inside each light's radius)"
                .to_string(),
        );
    }

    (out, skipped)
}

/// Translate an engine [`RefPose`] into a validated [`RefScene`] with diagnostics.
pub fn ref_scene_from_pose<'a>(
    pose: &RefPose<'a>,
    environment: RefEnvironment,
    units: &EngineUnits,
) -> Result<Translated<'a>, String> {
    if units.cell_constants.len() != 256 {
        return Err(format!("units.cell_constants must have 256 entries, got {}", units.cell_constants.len()));
    }

    let mut warnings = Vec::new();
    if pose.sky.enabled && pose.sky.sun_illuminance_lux.is_finite() && pose.sky.sun_illuminance_lux > 0.0 {
        let dir = sanitize_sun_dir(pose.sky.sun_dir);
        if dir[2] > 0.0 {
            if !pose.sky.sun_angular_radius.is_finite() || pose.sky.sun_angular_radius <= 0.0 {
                warnings.push(format!(
                    "sky.sun_angular_radius {} replaced with default {}",
                    pose.sky.sun_angular_radius,
                    SkySettings::default().sun_angular_radius
                ));
            } else if pose.sky.sun_angular_radius > 0.1 {
                return Err(format!("sky.sun_angular_radius must be in (0, 0.1], got {}", pose.sky.sun_angular_radius));
            }
        }
    }

    let sun = ref_sun_from_settings(&pose.sky);
    let textures = ref_textures_from_registry(pose.registry);
    let cell_overrides = ref_overrides_from_registry(pose.registry, pose.light_color, units, &mut warnings);
    let (lights, dynamic_lights_skipped) =
        ref_lights_from_dynamic(pose.world, pose.dynamic_lights, units, &mut warnings);

    let luminaires_ignored = pose.world.cells.iter().filter(|c| c.light.lit()).count();
    if luminaires_ignored > 0 {
        warnings.push(format!(
            "{luminaires_ignored} lit luminaire cell(s) in the world are lit on the GPU but not translated into the reference yet"
        ));
    }

    let mut scene = RefScene::new(pose.world);
    scene.meshes = pose.meshes.map(RefMeshes::from_frame);
    scene.textures = textures;
    scene.cell_materials = units.cell_constants.clone();
    scene.cell_overrides = cell_overrides;
    scene.sky = RefSky { sun, environment };
    scene.lights = lights;
    scene.legacy_mesh_emission_nits = units.legacy_mesh_emission_nits;
    scene.mesh_emission_nits = units.mesh_emission_nits;

    scene.validate()?;
    Ok(Translated { scene, luminaires_ignored, dynamic_lights_skipped, warnings })
}
