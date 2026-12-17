//! Changing a finished mesh: adding animation clips and rebuilding what was derived from them.

use super::{AnimationClip, ChannelValues, MeshAsset, link_nodes, name_unnamed_clips};

impl MeshAsset {
    /// Rebuild everything a finished mesh derives from its public fields: node links
    /// ([`MeshAsset::roots`] and every node's `children`, from the parents), the names of unnamed
    /// clips (`clip<N>`), the sizing ([`MeshAsset::norm_offset`], [`MeshAsset::norm_scale`],
    /// [`MeshAsset::target_height`]) and [`MeshAsset::rest_bvh`].
    ///
    /// Call it after editing `animations`, `nodes`, `parts`, `skin`, `import` or `sizing_bounds`
    /// by hand ([`MeshAsset::add_animation`] and its siblings call it for you). The bounds are
    /// measured again over every clip, so with [`super::MeshSizing::TargetHeight`] or a grounded
    /// origin a new clip that reaches outside the old box changes the mesh's scale or grounding;
    /// with [`super::MeshBounds::RestPose`] clips never change them. A mesh already in a registry
    /// is not updated: add the refreshed mesh again with `AssetRegistry::add_mesh(mesh, true)`.
    ///
    /// # Errors
    /// A hand-written `skin` that does not fit the mesh (more `skin.parts` entries than parts, a
    /// part whose `joints` or `weights` do not have one entry per vertex, a joint or skin index
    /// out of range, a negative or non-finite weight; the checks of [`MeshAsset::with_skin`]) gives
    /// an error that names the mesh and the problem, and the mesh is left as it was. A `skin.parts`
    /// list shorter than `parts` is accepted: the parts without an entry are posed by their node.
    pub fn refresh(&mut self) -> Result<(), String> {
        self.check_current_skin()?;
        self.roots = link_nodes(&mut self.nodes);
        name_unnamed_clips(&mut self.animations);
        self.compute_normalization();
        self.rest_bvh = self.compute_rest_bvh();
        Ok(())
    }

    /// [`MeshAsset::check_skin`] for the mesh's own `skin`, if it has one.
    fn check_current_skin(&self) -> Result<(), String> {
        match &self.skin {
            Some(skin) => self.check_skin(skin, false),
            None => Ok(()),
        }
    }

    /// `true` when the clips (their number, durations, channels, key times or key values) or the
    /// presence of skinned parts changed since the mesh was last sized, i.e.
    /// [`MeshAsset::animations`] or [`MeshAsset::skin`] were edited by hand and
    /// [`MeshAsset::refresh`] has not run since. The sizing and [`MeshAsset::rest_bvh`] then still
    /// describe the old clips. `AssetRegistry::add_mesh` rebuilds the rest BVH of such a mesh and
    /// records a warning. Not noticed: a change of the skin's weights or joints that leaves
    /// whether any part is skinned as it was, and edits of `nodes` or `parts`.
    pub fn needs_refresh(&self) -> bool {
        self.sized_stamp != self.sizing_stamp()
    }

    /// Add one clip to a finished mesh and [`MeshAsset::refresh`] it. Returns the clip's index;
    /// an unnamed clip is called `clip<index>`.
    ///
    /// # Errors
    /// The errors of [`MeshAsset::refresh`]; the mesh is then left as it was (the clip is not
    /// added).
    pub fn add_animation(&mut self, clip: AnimationClip) -> Result<usize, String> {
        self.check_current_skin()?;
        self.animations.push(clip);
        self.refresh()?;
        Ok(self.animations.len() - 1)
    }

    /// Add several clips and [`MeshAsset::refresh`] once (the bounds are measured once, over all
    /// clips). Returns the new clips' indices.
    ///
    /// # Errors
    /// The errors of [`MeshAsset::refresh`]; the mesh is then left as it was.
    pub fn add_animations(
        &mut self,
        clips: impl IntoIterator<Item = AnimationClip>,
    ) -> Result<std::ops::Range<usize>, String> {
        self.check_current_skin()?;
        let first = self.animations.len();
        self.animations.extend(clips);
        self.refresh()?;
        Ok(first..self.animations.len())
    }

    /// Replace every clip and [`MeshAsset::refresh`].
    ///
    /// # Errors
    /// The errors of [`MeshAsset::refresh`]; the mesh is then left as it was.
    pub fn set_animations(&mut self, clips: Vec<AnimationClip>) -> Result<(), String> {
        self.check_current_skin()?;
        self.animations = clips;
        self.refresh()
    }

    /// Fingerprint of what the sizing was computed for: the clips (number, durations, channel
    /// targets, key counts, times and values) and whether any part is skinned. Cheap (one pass
    /// over the keys).
    pub(crate) fn sizing_stamp(&self) -> u64 {
        const PRIME: u64 = 0x0000_0100_0000_01B3;
        let mut h: u64 = 0xCBF2_9CE4_8422_2325;
        let mut mix = |v: u64| {
            h = (h ^ v).wrapping_mul(PRIME);
        };
        mix(self.animations.len() as u64);
        mix(u64::from(self.is_skinned()));
        for clip in &self.animations {
            mix(u64::from(clip.duration.to_bits()));
            mix(clip.channels.len() as u64);
            for ch in &clip.channels {
                mix(ch.node_idx as u64);
                mix(ch.values.len() as u64);
                mix(ch.interpolation as u64);
                for t in &ch.times {
                    mix(u64::from(t.to_bits()));
                }
                match &ch.values {
                    ChannelValues::Translation(v) | ChannelValues::Scale(v) => {
                        v.iter().flatten().for_each(|x| mix(u64::from(x.to_bits())));
                    }
                    ChannelValues::Rotation(v) => v.iter().flatten().for_each(|x| mix(u64::from(x.to_bits()))),
                }
            }
        }
        h
    }
}
