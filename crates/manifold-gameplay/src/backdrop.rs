//! The session's horizon backdrop: distant scenery (hills, a skyline) painted on the physical sky
//! around and below the horizon, which the app hands to every view's renderer.

use crate::GameSession;
use manifold_core::world::Backdrop;
use std::sync::Arc;

impl GameSession {
    /// Set (or with `None` clear) the horizon backdrop, [`GameSession::sky_backdrop`]: an image
    /// wrapped around the horizon between two elevation angles ([`Backdrop`]: sRGB straight-alpha
    /// RGBA, elevations in radians, which may start below the horizon; `intensity` is the
    /// luminance of white in cd/m2), composited over the sky. Physical shading only (stylised
    /// shading ignores it). It is part of the sky itself, so primary rays that end in sky (also
    /// those leaving through an `open_boundary` edge, upward or downward), reflections, fog
    /// in-scatter and the light probes all show it: use it for distant hills beyond the world's
    /// edge, where the sky model alone shows a flat ground in `world.meta.sky.ground_albedo`.
    ///
    /// The app passes it to each view's renderer before drawing (`Renderer::set_backdrop_shared`).
    /// A change makes the renderer rebuild its environment map, so set it when the level starts
    /// or the scenery changes, not every frame with a new image. Setting an equal backdrop again
    /// keeps the shared copy and rebuilds nothing, but the call still compares the whole image
    /// with the current one (and the caller built a new one), so do not call it every frame
    /// either. It is not part of the world: [`GameSession::replace_world`] keeps it, while a new
    /// session (a `LevelManager` level load) starts without one, so set it in `on_level_loaded`.
    /// It is not saved in checkpoints; restoring one into this session keeps it.
    pub fn set_backdrop(&mut self, backdrop: Option<Backdrop>) {
        match (&self.sky_backdrop, backdrop) {
            // The same picture again: keep the shared copy the renderers already have.
            (Some(old), Some(new)) if **old == new => {}
            (_, new) => self.sky_backdrop = new.map(Arc::new),
        }
    }

    /// The backdrop set with [`GameSession::set_backdrop`] (the value of
    /// [`GameSession::sky_backdrop`]), shared (`Arc`) so that every view's renderer can tell
    /// cheaply whether it changed.
    pub fn backdrop(&self) -> Option<&Arc<Backdrop>> {
        self.sky_backdrop.as_ref()
    }
}
