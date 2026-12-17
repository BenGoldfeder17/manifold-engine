//! # Manifold Core (`manifold-core`)
//!
//! Unified Euclidean and Non-Euclidean spatial foundation of **Manifold Engine**.
//!
//! - **Charts & Portals (`world`, `topo`)**: Represents 3D spaces as unit-square cell charts glued
//!   along cardinal edges. Supports strict 3D Euclidean rooms/courtyards (`EuclideanEmbedding`)
//!   AND impossible non-Euclidean manifolds (cone pillars, Möbius mirror corridors, pocket spaces,
//!   hyperbolic tilings, endless ramps).
//! - **CPU/GPU Mathematical Twin (`march`, `solid`, `gpu`, `wgsl`)**: Exact CPU ray marcher,
//!   224-byte `GpuCell` layout, and generated WGSL shader prelude so CPU gameplay and GPU ray
//!   tracing agree pixel-for-pixel.
//! - **Portal-Aware Collision (`motion`)**: Sliding cylinder movement that seamlessly transports
//!   headings, velocities, and handedness across portals.
//! - **Navigation (`nav`)**: Path queries for agents a game moves itself: cell routes
//!   ([`cell_path`]) and sub-cell grid paths round obstacles and through portals ([`find_path`],
//!   walked with a [`PathFollower`]).
//! - **Declarative Blueprints (`blueprint`) & Validator (`validate`)**: Author levels in Rust or
//!   `.toml`/`.ron`/`.json` blueprints and lint topological, collision, and reachability invariants.

#![forbid(unsafe_code)]

pub mod blueprint;
pub mod builder;
pub mod consts;
pub mod follow;
pub mod gpu;
pub mod march;
pub mod motion;
pub mod nav;
pub mod portal;
pub mod rng;
pub mod sky;
pub mod solid;
pub mod splat;
pub mod topo;
pub mod validate;
pub mod view;
pub mod visuals;
pub mod water;
pub mod wgsl;
pub mod world;

pub use blueprint::{
    BlueprintConstraintDef, BlueprintForceFieldDef, BlueprintNpcDef, CardinalSide, ConnectionBlueprint,
    EdgeVisualsBlueprint, LevelBlueprint, RoomBlueprint,
};
pub use builder::{Anchor, AnchorKind, Patch, Piece, PieceFn, PieceParams, Port, WorldBuilder};
pub use gpu::{GpuCell, LIGHTS_PER_CELL, LightBake, LightRef, pack_cell, pack_cells};
pub use march::{Hit, Surf, clear_line, is_open_sky_cell, march, march_physical, march_primary};
pub use motion::{Body, Moved, can_stand, try_move};
pub use nav::{
    NavOptions, NavPath, NavPoint, NavSteer, PathFollower, cell_path, direction_to, door_point, find_path,
    next_step_edge, walk_clear,
};
pub use portal::{GlueHandle, RuntimePortal};
pub use rng::Rng;
pub use sky::{SkyNoteKind, physical_sky_notes, physical_sky_notes_by_kind};
pub use splat::{FloorLine, FloorSplat};
pub use topo::{
    EDGE_A, EDGE_N, EDGE_T, EuclideanEmbedding, Unfolded, V2, Xf, edge_xf, find_relative_xf, locate, unfold,
    unfold_all, vertex_ring,
};
pub use validate::{Report, Stats, can_walk, validate, walk_distances, walk_distances_to};
pub use view::{
    Camera, ExposureMode, GameStatus, GpuSprite, HudPanels, HudState, MAX_PLAYERS, MAX_SPRITES, NO_OWNER,
    PostEffectsState, PostProfile, SoundAt, SoundCue, SoundKind, SpriteInst, StatusText, hear,
};
pub use visuals::{EdgeVisuals, FrameTint};
pub use water::WaterSurface;
pub use world::{
    ActorSpawnDef, Backdrop, Cell, CellId, CloudLayer, ConstraintDef, ConstraintKind, DialogueChoiceDef,
    DialogueNodeDef, Edge, EdgeKind, ForceFieldDef, ForceFieldKind, GeometryMode, HeightFog, LevelMeta, Light,
    MoonSettings, NO_CELL, NightSky, NpcBehavior, NpcDisposition, NpcRole, NpcSpawnDef, Plane, Pose, SkyModel,
    SkySettings, World, sun_from_time,
};
