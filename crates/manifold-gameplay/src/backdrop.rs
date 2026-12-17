//! The session's horizon backdrop: distant scenery (hills, a skyline) painted on the physical sky
//! around and below the horizon, which the app hands to every view's renderer.

use crate::GameSession;
use manifold_core::world::Backdrop;
use std::sync::Arc;

impl GameSession {
    /// Set (or with `None` clear) the horizon backdrop: an image wrapped around the horizon
    /// between two elevation angles ([`Backdrop`]: sRGB straight-alpha RGBA, elevations in
    /// radians, which may start below the horizon; `intensity` is the luminance of white in
    /// cd/m2), composited over the sky. Physical shading only (stylised shading ignores it). It
    /// is part of the sky itself, so primary rays that end in sky (also those leaving through an
    /// `open_boundary` edge, upward or downward), reflections, fog in-scatter and the light
    /// probes all show it: use it for distant hills beyond the world's edge, where the sky model
    /// alone shows a flat ground in `world.meta.sky.ground_albedo`.
    ///
    /// The app passes it to each view's renderer before drawing (`Renderer::sync_backdrop`).
    /// A change makes the renderer rebuild its environment map, so set it when the level starts
    /// or the scenery changes, not every frame with a new image. Setting an equal backdrop again
    /// rebuilds nothing, but the call still compares the whole image with the current one (and the
    /// caller built a new one), so do not call it every frame either. Like the other session
    /// settings it belongs to this session: a new session (level load,
    /// [`GameSession::replace_world`]) has none, so set it again in `on_level_loaded`. It is not
    /// saved in checkpoints; restoring one into this session keeps it.
    pub fn set_backdrop(&mut self, backdrop: Option<Backdrop>) {
        match (&self.backdrop, backdrop) {
            // The same picture again: keep the shared copy the renderers already have.
            (Some(old), Some(new)) if **old == new => {}
            (_, new) => self.backdrop = new.map(Arc::new),
        }
    }

    /// The backdrop set with [`GameSession::set_backdrop`], shared (`Arc`) so that every view's
    /// renderer can tell cheaply whether it changed.
    pub fn backdrop(&self) -> Option<&Arc<Backdrop>> {
        self.backdrop.as_ref()
    }
}
