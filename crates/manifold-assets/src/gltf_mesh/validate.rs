//! Checks of a mesh's numbers before it reaches a BVH: [`MeshAsset::validate`].

use super::{ChannelValues, MAX_SKIN_INFLUENCES, MeshAsset, MeshSkin};

fn finite3(v: [f32; 3]) -> bool {
    v.iter().all(|x| x.is_finite())
}

impl MeshAsset {
    /// Check that every number the mesh's geometry is built from is finite, so a broken generator
    /// gives an error that names the mesh instead of a broken BVH or NaN texture coordinates on the
    /// GPU. `AssetRegistry::add_mesh` (and `add_mesh_group`) call it and refuse the mesh;
    /// [`super::MeshBuilder::build`] calls it too.
    ///
    /// Reported (the first problem found, as `mesh '<id>': ...` with the part, vertex, triangle,
    /// node, clip or channel index): a vertex position, texture coordinate or colour, a vertex
    /// tangent, a triangle's `metallic` or `alpha_cutoff`, a node's translation, rotation, scale or
    /// base matrix, a clip duration, a keyframe time or value of a well-formed channel,
    /// [`MeshAsset::norm_offset`] or [`MeshAsset::norm_scale`] that is NaN or infinite, a
    /// `norm_scale` that is not positive, for a skinned mesh what [`MeshAsset::with_skin`] refuses
    /// except that `skin.parts` may have fewer entries than the mesh has parts (those parts are
    /// posed by their node; more entries are refused), and finite values that overflow when the rest pose is evaluated (a vertex whose
    /// posed position is not finite).
    ///
    /// Not checked: normals (a normal that is NaN, zero or missing falls back to the face normal,
    /// which is how a mesh without normals is written), triangle indices out of range (such
    /// triangles are left out, as before), overflow in a clip's poses other than the rest pose,
    /// huge but finite values, and texture data. The glTF importer replaces non-finite texture
    /// coordinates, colours and tangents of a file and says so in its import report, so a `.glb`
    /// is refused only for the values that shape it. The cost is two passes over the vertices
    /// (one of them posing the positions) and one over the keys.
    pub fn validate(&self) -> Result<(), String> {
        self.validate_source()?;
        self.validate_norm()?;
        self.validate_rest_pose()
    }

    /// The overflow part of [`MeshAsset::validate`]: every vertex a triangle uses stays finite
    /// when the rest pose's node or joint transforms are applied. Call after `validate_source`.
    pub(super) fn validate_rest_pose(&self) -> Result<(), String> {
        match self.rest_pose_overflow() {
            Some((pi, vi)) => Err(format!(
                "mesh '{}': part {pi} vertex {vi} is not finite in the rest pose (its position overflows \
                 when the node or joint transforms are applied)",
                self.id
            )),
            None => Ok(()),
        }
    }

    /// The normalisation part of [`MeshAsset::validate`].
    pub(super) fn validate_norm(&self) -> Result<(), String> {
        if !finite3(self.norm_offset) || !self.norm_scale.is_finite() || self.norm_scale <= 0.0 {
            return Err(format!(
                "mesh '{}': the normalisation is not usable (norm_offset {:?}, norm_scale {})",
                self.id, self.norm_offset, self.norm_scale
            ));
        }
        Ok(())
    }

    /// [`MeshAsset::validate`] without the normalisation values (for a mesh that is not sized yet).
    pub(super) fn validate_source(&self) -> Result<(), String> {
        let id = &self.id;
        for (pi, part) in self.parts.iter().enumerate() {
            let tangents = &part.surface.tangents;
            for (vi, v) in part.vertices.iter().enumerate() {
                let what = if !finite3(v.pos) {
                    return Err(format!(
                        "mesh '{id}': part {pi} vertex {vi} has a non-finite position ({}, {}, {})",
                        v.pos[0], v.pos[1], v.pos[2]
                    ));
                } else if !v.uv.iter().all(|x| x.is_finite()) {
                    format!("texture coordinate ({}, {})", v.uv[0], v.uv[1])
                } else if !v.color.iter().all(|x| x.is_finite()) {
                    format!("colour ({}, {}, {}, {})", v.color[0], v.color[1], v.color[2], v.color[3])
                } else if let Some(t) = tangents.get(vi).filter(|t| !t.iter().all(|x| x.is_finite())) {
                    format!("tangent ({}, {}, {}, {})", t[0], t[1], t[2], t[3])
                } else {
                    continue;
                };
                return Err(format!("mesh '{id}': part {pi} vertex {vi} has a non-finite {what}"));
            }
            for (ti, tri) in part.tris.iter().enumerate() {
                let (what, value) = if !tri.metallic.is_finite() {
                    ("metallic", tri.metallic)
                } else if !tri.alpha_cutoff.is_finite() {
                    ("alpha_cutoff", tri.alpha_cutoff)
                } else {
                    continue;
                };
                return Err(format!("mesh '{id}': part {pi} triangle {ti} has a non-finite {what} ({value})"));
            }
        }
        for (ni, node) in self.nodes.iter().enumerate() {
            let what = if !finite3(node.translation) {
                "translation"
            } else if !node.rotation.iter().all(|x| x.is_finite()) {
                "rotation"
            } else if !finite3(node.scale) {
                "scale"
            } else if node.base_matrix.is_some_and(|m| !m.iter().flatten().all(|x| x.is_finite())) {
                "base matrix"
            } else {
                continue;
            };
            return Err(format!("mesh '{id}': node {ni} ('{}') has a non-finite {what}", node.name));
        }
        for (ci, clip) in self.animations.iter().enumerate() {
            if !clip.duration.is_finite() {
                return Err(format!(
                    "mesh '{id}': clip {ci} ('{}') has a non-finite duration ({})",
                    clip.name, clip.duration
                ));
            }
            for (chi, ch) in clip.channels.iter().enumerate() {
                // Channels that are not well formed, or name no node, are never sampled.
                if !ch.is_well_formed() || ch.node_idx >= self.nodes.len() {
                    continue;
                }
                let values_finite = match &ch.values {
                    ChannelValues::Translation(v) | ChannelValues::Scale(v) => v.iter().all(|x| finite3(*x)),
                    ChannelValues::Rotation(v) => v.iter().all(|q| q.iter().all(|x| x.is_finite())),
                };
                let what = if !ch.times.iter().all(|t| t.is_finite()) {
                    "keyframe time"
                } else if !values_finite {
                    "keyframe value"
                } else {
                    continue;
                };
                return Err(format!(
                    "mesh '{id}': clip {ci} ('{}') channel {chi} (node {}) has a non-finite {what}",
                    clip.name, ch.node_idx
                ));
            }
        }
        match &self.skin {
            Some(skin) => self.check_skin(skin, false),
            None => Ok(()),
        }
    }

    /// What [`MeshAsset::with_skin`] requires of `skin` for this mesh's parts and nodes. With
    /// `exact` set, `skin.parts` must have one entry per part (what `with_skin` and the builder
    /// demand). Without it a shorter list passes, as the posing code has always allowed: a part
    /// without an entry is posed by its node like a rigid part, so a game that pushes a rigid
    /// part onto a skinned mesh after `with_skin` keeps working. A longer list is refused.
    pub(super) fn check_skin(&self, skin: &MeshSkin, exact: bool) -> Result<(), String> {
        if skin.parts.len() > self.parts.len() || (exact && skin.parts.len() != self.parts.len()) {
            return Err(format!(
                "mesh '{}': skin.parts has {} entries but mesh has {} parts",
                self.id,
                skin.parts.len(),
                self.parts.len()
            ));
        }
        for (si, s) in skin.skins.iter().enumerate() {
            if s.inverse_bind.len() != s.joints.len() {
                return Err(format!(
                    "mesh '{}': skin #{si} ('{}') has {} inverse bind matrices for {} joints",
                    self.id,
                    s.name,
                    s.inverse_bind.len(),
                    s.joints.len()
                ));
            }
            for (ji, &node_idx) in s.joints.iter().enumerate() {
                if node_idx >= self.nodes.len() {
                    return Err(format!(
                        "mesh '{}': skin #{si} ('{}') joint {ji} names node {node_idx} (mesh has {} nodes)",
                        self.id,
                        s.name,
                        self.nodes.len()
                    ));
                }
            }
            for (ji, ibm) in s.inverse_bind.iter().enumerate() {
                if !ibm.iter().flatten().all(|v| v.is_finite()) {
                    return Err(format!(
                        "mesh '{}': skin #{si} ('{}') inverse bind matrix {ji} contains a non-finite value",
                        self.id, s.name
                    ));
                }
            }
        }
        for (pi, opt_ps) in skin.parts.iter().enumerate() {
            let Some(ps) = opt_ps else {
                continue;
            };
            let Some(s) = skin.skins.get(ps.skin) else {
                return Err(format!(
                    "mesh '{}': part {pi} references skin {} (only {} skins)",
                    self.id,
                    ps.skin,
                    skin.skins.len()
                ));
            };
            let vcount = self.parts[pi].vertices.len();
            if ps.joints.len() != vcount || ps.weights.len() != vcount {
                return Err(format!(
                    "mesh '{}': part {pi} has {vcount} vertices but skin has {} joints and {} weights",
                    self.id,
                    ps.joints.len(),
                    ps.weights.len()
                ));
            }
            let njoints = s.joints.len();
            for (vi, (js, ws)) in ps.joints.iter().zip(&ps.weights).enumerate() {
                for k in 0..MAX_SKIN_INFLUENCES {
                    let w = ws[k];
                    if !w.is_finite() || w < 0.0 {
                        return Err(format!(
                            "mesh '{}': part {pi} vertex {vi} influence {k} has invalid weight {w}",
                            self.id
                        ));
                    }
                    if w != 0.0 && (js[k] as usize) >= njoints {
                        return Err(format!(
                            "mesh '{}': part {pi} vertex {vi} names joint {} but skin '{}' has {njoints} joints",
                            self.id, js[k], s.name
                        ));
                    }
                }
            }
        }
        Ok(())
    }
}
