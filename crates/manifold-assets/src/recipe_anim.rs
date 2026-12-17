//! Rest rotations and named, keyframed animation clips of mesh recipes (`[[clips]]` in a
//! `assets/recipes/meshes/<slug>.toml`), compiled into [`AnimationClip`]s.

use std::collections::{BTreeSet, HashMap};

use serde::{Deserialize, Serialize};

use crate::gltf_mesh::{AnimChannel, AnimationClip, ChannelValues, Interpolation, MeshNode};
use crate::math::{Quat, quat_from_euler_deg, quat_mul, quat_normalize};

/// Accepted `interpolation` names of a recipe track.
pub const MESH_INTERPOLATIONS: &[&str] = &["linear", "step"];

fn default_root_node() -> String {
    "root".into()
}
fn default_interpolation() -> String {
    "linear".into()
}

/// One named animation clip of a [`crate::MeshRecipe`] (`[[clips]]`). Actors, NPCs, extra meshes
/// and player avatars pick a clip by this name (`anim_clip`, `AvatarClips`); every clip loops.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MeshClipRecipe {
    /// Clip name, unique in the recipe and not empty. `"default"` is taken when any node of the
    /// recipe uses a preset `anim` (the presets form the clip of that name, clip 0).
    pub name: String,
    /// Length in seconds (positive, at least the last key time). Default: the last key time of
    /// the clip's tracks.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration: Option<f32>,
    #[serde(default)]
    pub tracks: Vec<MeshTrackRecipe>,
}

impl Default for MeshClipRecipe {
    /// An empty clip (no name, no tracks); it needs both to compile.
    fn default() -> Self {
        Self { name: String::new(), duration: None, tracks: Vec::new() }
    }
}

/// Keyframes of one node in a [`MeshClipRecipe`] (`[[clips.tracks]]`): `times` in seconds and,
/// for each property that is given, one value per time.
///
/// A value is the node's local position, rotation or scale at that time and **replaces** the
/// node's rest value while the clip plays (it is not added to it), so a position track of a node
/// resting at `[0, 0, 0.5]` must contain `[0, 0, 0.5]` where the node should be at rest. With
/// `relative = true` the values are offsets from the rest pose instead: positions are added to
/// the rest position, rotations are applied in the node's rest frame (`rest * key`) and scales
/// multiply the rest scale. A property without values keeps the node's rest value.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MeshTrackRecipe {
    /// The node the track moves (`"root"` or a `[[nodes]]` name).
    #[serde(default = "default_root_node")]
    pub node: String,
    /// Key times in seconds: not negative and strictly increasing.
    #[serde(default)]
    pub times: Vec<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub position: Option<Vec<[f32; 3]>>,
    /// Euler angles in degrees per key: about X, then Y, then Z, about the parent's axes (as the
    /// `rotation` of nodes and parts). Between two keys the node turns the short way, so keep
    /// consecutive keys less than 180 degrees apart.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rotation: Option<Vec<[f32; 3]>>,
    /// Quaternions `[x, y, z, w]` per key, instead of `rotation`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rotation_quat: Option<Vec<[f32; 4]>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale: Option<Vec<[f32; 3]>>,
    /// `"linear"` (default) or `"step"` (hold each key until the next).
    #[serde(default = "default_interpolation")]
    pub interpolation: String,
    /// Values are offsets from the node's rest pose (see the type's documentation).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub relative: bool,
}

impl Default for MeshTrackRecipe {
    /// A track of `root` with no keys, linear and absolute.
    fn default() -> Self {
        Self {
            node: default_root_node(),
            times: Vec::new(),
            position: None,
            rotation: None,
            rotation_quat: None,
            scale: None,
            interpolation: default_interpolation(),
            relative: false,
        }
    }
}

/// The rest rotation given by a recipe's `rotation` (Euler degrees) or `rotation_quat` key:
/// `None` when neither is set. `what` names the node or part in errors.
pub(crate) fn recipe_rotation(
    euler: Option<[f32; 3]>,
    quat: Option<[f32; 4]>,
    what: &str,
) -> Result<Option<Quat>, String> {
    match (euler, quat) {
        (Some(_), Some(_)) => Err(format!("{what}: `rotation` and `rotation_quat` are both set; give one")),
        (Some(e), None) => euler_key(e, &format!("{what}: rotation")).map(Some),
        (None, Some(q)) => quat_key(q, &format!("{what}: rotation_quat")).map(Some),
        (None, None) => Ok(None),
    }
}

fn euler_key(e: [f32; 3], what: &str) -> Result<Quat, String> {
    if e.iter().all(|v| v.is_finite()) {
        Ok(quat_from_euler_deg(e))
    } else {
        Err(format!("{what} {e:?} has a value that is not a finite number (degrees about x, y, z)"))
    }
}

fn quat_key(q: [f32; 4], what: &str) -> Result<Quat, String> {
    if !q.iter().all(|v| v.is_finite()) {
        return Err(format!("{what} {q:?} has a value that is not a finite number"));
    }
    if q.iter().map(|v| v * v).sum::<f32>() < 1.0e-12 {
        return Err(format!("{what} {q:?} is a zero quaternion; the identity is [0, 0, 0, 1]"));
    }
    Ok(quat_normalize(q))
}

fn finite_keys(v: &[[f32; 3]], what: &str) -> Result<(), String> {
    match v.iter().position(|k| !k.iter().all(|c| c.is_finite())) {
        Some(i) => Err(format!("{what}: key {i} {:?} has a value that is not a finite number", v[i])),
        None => Ok(()),
    }
}

/// Compile a recipe's `[[clips]]` against its node table. `has_preset_clip` says whether the
/// node presets already produced the clip `"default"`.
pub(crate) fn compile_clips(
    slug: &str,
    clips: &[MeshClipRecipe],
    nodes: &[MeshNode],
    name_to_idx: &HashMap<String, usize>,
    has_preset_clip: bool,
) -> Result<Vec<AnimationClip>, String> {
    let mut out = Vec::with_capacity(clips.len());
    let mut names: BTreeSet<&str> = BTreeSet::new();
    for (ci, clip) in clips.iter().enumerate() {
        let name = clip.name.trim();
        if name.is_empty() {
            return Err(format!("mesh recipe '{slug}': clip #{ci} has no name"));
        }
        let at = format!("mesh recipe '{slug}': clip '{name}'");
        if !names.insert(name) {
            return Err(format!("{at} is declared twice"));
        }
        if name == "default" && has_preset_clip {
            return Err(format!(
                "{at}: the name is taken by the clip made from the nodes' `anim` presets; rename the clip or set those nodes to anim = \"none\""
            ));
        }
        if clip.tracks.is_empty() {
            return Err(format!("{at} has no [[clips.tracks]]"));
        }
        let mut channels: Vec<AnimChannel> = Vec::new();
        let mut used: BTreeSet<(usize, u8)> = BTreeSet::new();
        let mut last_key = 0.0f32;
        for (ti, track) in clip.tracks.iter().enumerate() {
            let at = format!("{at} track #{ti} (node '{}')", track.node);
            let node_idx = *name_to_idx.get(&track.node).ok_or_else(|| {
                let known: Vec<&str> = nodes.iter().map(|n| n.name.as_str()).collect();
                format!("{at}: unknown node (declared nodes: {})", known.join(", "))
            })?;
            let rest = &nodes[node_idx];
            let interpolation = match crate::forge::choose(
                &format!("interpolation in {at}"),
                &track.interpolation,
                MESH_INTERPOLATIONS,
            )?
            .as_str()
            {
                "step" => Interpolation::Step,
                _ => Interpolation::Linear,
            };
            if track.times.is_empty() {
                return Err(format!("{at}: `times` is empty"));
            }
            if let Some(i) = track.times.iter().position(|t| !t.is_finite() || *t < 0.0) {
                return Err(format!("{at}: time {i} ({}) is not a finite number of seconds from 0", track.times[i]));
            }
            if let Some(i) = track.times.windows(2).position(|w| w[1] <= w[0]) {
                return Err(format!(
                    "{at}: times must increase, but time {} ({}) is not after time {i} ({})",
                    i + 1,
                    track.times[i + 1],
                    track.times[i]
                ));
            }
            last_key = last_key.max(*track.times.last().unwrap_or(&0.0));
            if track.rotation.is_some() && track.rotation_quat.is_some() {
                return Err(format!("{at}: `rotation` and `rotation_quat` are both set; give one"));
            }
            let count = |key: &str, len: usize| -> Result<(), String> {
                if len == track.times.len() {
                    Ok(())
                } else {
                    Err(format!("{at}: `{key}` has {len} values for {} times", track.times.len()))
                }
            };
            let mut claim = |key: &str, slot: u8| -> Result<(), String> {
                if used.insert((node_idx, slot)) {
                    Ok(())
                } else {
                    Err(format!("{at}: the clip already has a {key} track for this node"))
                }
            };
            let before = channels.len();
            if let Some(v) = &track.position {
                count("position", v.len())?;
                finite_keys(v, &format!("{at}: position"))?;
                claim("position", 0)?;
                let r = rest.translation;
                let values = if track.relative {
                    v.iter().map(|k| [r[0] + k[0], r[1] + k[1], r[2] + k[2]]).collect()
                } else {
                    v.clone()
                };
                channels.push(AnimChannel {
                    node_idx,
                    times: track.times.clone(),
                    values: ChannelValues::Translation(values),
                    interpolation,
                });
            }
            let quats: Option<Vec<Quat>> = match (&track.rotation, &track.rotation_quat) {
                (Some(v), _) => {
                    count("rotation", v.len())?;
                    Some(
                        v.iter()
                            .enumerate()
                            .map(|(i, e)| euler_key(*e, &format!("{at}: rotation key {i}")))
                            .collect::<Result<_, _>>()?,
                    )
                }
                (None, Some(v)) => {
                    count("rotation_quat", v.len())?;
                    Some(
                        v.iter()
                            .enumerate()
                            .map(|(i, q)| quat_key(*q, &format!("{at}: rotation_quat key {i}")))
                            .collect::<Result<_, _>>()?,
                    )
                }
                (None, None) => None,
            };
            if let Some(mut quats) = quats {
                claim("rotation", 1)?;
                if track.relative {
                    for q in &mut quats {
                        *q = quat_normalize(quat_mul(rest.rotation, *q));
                    }
                }
                // Keep neighbouring keys in one hemisphere, so interpolation takes the short way.
                for i in 1..quats.len() {
                    let (a, b) = (quats[i - 1], quats[i]);
                    if a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3] < 0.0 {
                        quats[i] = [-b[0], -b[1], -b[2], -b[3]];
                    }
                }
                channels.push(AnimChannel {
                    node_idx,
                    times: track.times.clone(),
                    values: ChannelValues::Rotation(quats),
                    interpolation,
                });
            }
            if let Some(v) = &track.scale {
                count("scale", v.len())?;
                finite_keys(v, &format!("{at}: scale"))?;
                claim("scale", 2)?;
                let r = rest.scale;
                let values = if track.relative {
                    v.iter().map(|k| [r[0] * k[0], r[1] * k[1], r[2] * k[2]]).collect()
                } else {
                    v.clone()
                };
                channels.push(AnimChannel {
                    node_idx,
                    times: track.times.clone(),
                    values: ChannelValues::Scale(values),
                    interpolation,
                });
            }
            if channels.len() == before {
                return Err(format!(
                    "{at}: no values; give at least one of `position`, `rotation`, `rotation_quat`, `scale`"
                ));
            }
        }
        let duration = match clip.duration {
            Some(d) if !(d.is_finite() && d > 0.0) => {
                return Err(format!("{at}: duration must be a positive number of seconds, got {d}"));
            }
            Some(d) if d < last_key => {
                return Err(format!("{at}: duration {d} is shorter than its last key time {last_key}"));
            }
            Some(d) => d,
            None if last_key > 0.0 => last_key,
            None => {
                return Err(format!(
                    "{at}: every key is at 0 s, so the clip has no length; add later keys or set `duration`"
                ));
            }
        };
        out.push(AnimationClip::named(name, duration, channels));
    }
    Ok(out)
}
