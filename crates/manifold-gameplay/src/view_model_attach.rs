//! View models attached to other view models: an arm that follows the tool it holds, a scope
//! on a rifle, a magazine in a hand.
//!
//! A view model is an [`Actor`] with `view_model: Some(ViewModelMount)`, placed from the
//! holder's camera every frame. An actor with [`Actor::view_model_parent`] set is placed in
//! the *model frame* of another view-model actor instead, so when the game swings, bobs or
//! recoils the parent's mount, the attached mesh moves with it as one rigid piece.
//! [`ViewModelMount::attached`] is the same composition for a game that places things itself.

use crate::{Actor, GameSession, ViewModelMount, yaw_tilt_of_axes};
use manifold_assets::{MeshTilt, mesh_axes};

/// Where an attached view model sits on its parent ([`Actor::view_model_parent`]).
#[derive(Clone, Debug, PartialEq)]
pub struct ViewModelAttach {
    /// Id of the parent actor, which must be alive and have `view_model: Some(..)` (one level:
    /// a parent that is itself attached is not followed).
    pub parent: String,
    /// Position of this mesh's origin in the parent's model frame, in cells: `[forward, left,
    /// up]` of the parent mesh as it is mounted (not multiplied by either actor's `scale`).
    pub offset: [f32; 3],
    /// Yaw, pitch and roll of this mesh relative to the parent mesh (radians; the signs of
    /// [`ViewModelMount`]'s angles).
    pub yaw: f32,
    pub pitch: f32,
    pub roll: f32,
}

impl ViewModelAttach {
    /// Attached at `offset` in `parent`'s model frame, with the parent's orientation.
    pub fn new(parent: impl Into<String>, offset: [f32; 3]) -> Self {
        Self { parent: parent.into(), offset, yaw: 0.0, pitch: 0.0, roll: 0.0 }
    }
}

impl ViewModelMount {
    /// The mount of a mesh rigidly attached to the mesh this mount holds: its origin at `offset`
    /// (`[forward, left, up]` in this mount's model frame, cells) and turned by `yaw`, `pitch`,
    /// `roll` relative to it. The result is an ordinary camera-relative mount for the same
    /// player, so `m.attached(o, y, p, r).place(camera)` is where the attached mesh goes while
    /// `m.place(camera)` is where the parent goes, at any camera pitch and roll and in mirrored
    /// charts. Zero offset and angles give this mount back.
    pub fn attached(&self, offset: [f32; 3], yaw: f32, pitch: f32, roll: f32) -> ViewModelMount {
        // Everything in the camera's own frame (forward, screen left, screen up), where a mount
        // without angles has the identity axes.
        let parent = mesh_axes(self.yaw, MeshTilt::new(self.pitch, self.roll), false);
        let in_camera =
            |v: [f32; 3]| [0, 1, 2].map(|k| parent[0][k] * v[0] + parent[1][k] * v[1] + parent[2][k] * v[2]);
        let o = in_camera(offset);
        let [fwd, left, up] = mesh_axes(yaw, MeshTilt::new(pitch, roll), false).map(in_camera);
        let (yaw, tilt) = yaw_tilt_of_axes(fwd, left, up);
        ViewModelMount {
            forward: self.forward + o[0],
            right: self.right - o[1],
            up: self.up + o[2],
            yaw,
            pitch: tilt.pitch,
            roll: tilt.roll,
            player: self.player,
        }
    }
}

impl Actor {
    /// Whether this actor is a first-person view model: mounted on a camera (`view_model`) or
    /// attached to another view model (`view_model_parent`). View models have no physics body,
    /// run no archetype behaviour and cannot be interacted with, pushed or shot.
    pub fn is_view_model(&self) -> bool {
        self.view_model.is_some() || self.view_model_parent.is_some()
    }
}

impl GameSession {
    /// The camera-relative mount `actor` is drawn with this frame: its own `view_model`, or for
    /// an attached view model its parent's mount composed with the attachment
    /// ([`ViewModelMount::attached`]). `None` for an actor that is no view model, and for an
    /// attached one whose parent is missing, dead or not mounted on a camera (a parent without a
    /// mesh works as an invisible pivot).
    pub fn view_model_mount(&self, actor: &Actor) -> Option<ViewModelMount> {
        if let Some(m) = actor.view_model {
            return Some(m);
        }
        let at = actor.view_model_parent.as_ref()?;
        let parent = self.actors.iter().find(|p| p.id == at.parent && p.alive)?;
        Some(parent.view_model?.attached(at.offset, at.yaw, at.pitch, at.roll))
    }

    /// Report (once per actor id) attached view models whose parent cannot hold them, in
    /// [`GameSession::setup_warnings`].
    pub(crate) fn check_view_model_parents(&mut self) {
        let mut new = Vec::new();
        for a in &self.actors {
            let Some(at) = &a.view_model_parent else { continue };
            if !a.alive || a.view_model.is_some() || self.warned_view_model_parents.contains(&a.id) {
                continue;
            }
            // The parent `view_model_mount` draws with: a live actor with that id first (a dead
            // one may share it, e.g. a tool respawned under its old id), else any.
            let live = self.actors.iter().find(|p| p.id == at.parent && p.alive);
            let why = match live.or_else(|| self.actors.iter().find(|p| p.id == at.parent)) {
                None => "is not in the session",
                Some(p) if !p.alive => "is not alive",
                Some(p) if p.view_model.is_none() && p.view_model_parent.is_some() => {
                    "is itself attached (attachments are one level deep)"
                }
                Some(p) if p.view_model.is_none() => "is not a view model",
                Some(_) => continue,
            };
            new.push((a.id.clone(), format!("actor '{}': view-model parent '{}' {why}; not drawn", a.id, at.parent)));
        }
        for (id, msg) in new {
            if self.warned_view_model_parents.insert(id) {
                eprintln!("manifold-gameplay: warning: {msg}");
                self.setup_warnings.push(msg);
            }
        }
    }
}
