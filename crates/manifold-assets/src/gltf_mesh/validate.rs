//! Checks of a mesh's numbers before it reaches a BVH: [`MeshAsset::validate`].

use super::{ChannelValues, MAX_SKIN_INFLUENCES, MeshAsset, MeshSkin};

fn finite3(v: [f32; 3]) -> bool {
    v.iter().all(|x| x.is_finite())
}

impl MeshAsset {
    /// Check that every number the mesh's geometry is built from is finite, so a broken generator
    /// gives an error that names the mesh instead of a broken BVH. `AssetRegistry::add_mesh` (and
    /// `add_mesh_group`) call it and refuse the mesh; [`super::MeshBuilder::build`] calls it too.
    ///
    /// Reported (the first problem found, as `mesh '<id>': ...` with the part, vertex, node, clip
    /// or channel index): a vertex position, a node's translation, rotation, scale or base matrix,
    /// a clip duration, a keyframe time or value of a well-formed channel, [`MeshAsset::norm_offset`]
    /// or [`MeshAsset::norm_scale`] that is NaN or infinite, a `norm_scale` that is not positive,
    /// and, for a skinned mesh, everything [`MeshAsset::with_skin`] refuses.
    ///
    /// Not checked: normals, texture coordinates, colours and tangents (a NaN normal falls back to
    /// the face normal), triangle indices out of range (such triangles are left out, as before),
    /// huge but finite values, and texture data. The cost is one pass over the vertices and keys.
    pub fn validate(&self) -> Result<(), String> {
        self.validate_source()?;
        self.validate_norm()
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
            if let Some((vi, v)) = part.vertices.iter().enumerate().find(|(_, v)| !finite3(v.pos)) {
                return Err(format!(
                    "mesh '{id}': part {pi} vertex {vi} has a non-finite position ({}, {}, {})",
                    v.pos[0], v.pos[1], v.pos[2]
                ));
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
            Some(skin) => self.check_skin(skin),
            None => Ok(()),
        }
    }

    /// What [`MeshAsset::with_skin`] requires of `skin` for this mesh's parts and nodes.
    pub(super) fn check_skin(&self, skin: &MeshSkin) -> Result<(), String> {
        if skin.parts.len() != self.parts.len() {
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
