//! Camera optics, billboard sprites, spatialized portal audio cues, HUD state, and post-processing profiles.

use crate::topo::{pass_sight, unfold_all};
use crate::world::{CellId, Pose, World};
use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

/// Camera state inside a specific manifold cell chart.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Camera {
    pub cell: CellId,
    pub pos: [f32; 3],
    pub yaw: f32,
    pub pitch: f32,
    pub roll: f32,
    pub mirror: bool,
    pub fov_y: f32,
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            cell: 0,
            pos: [0.5, 0.5, crate::consts::EYE],
            yaw: 0.0,
            pitch: 0.0,
            roll: 0.0,
            mirror: false,
            fov_y: 62.0_f32.to_radians(),
        }
    }
}

impl Camera {
    pub fn basis(&self) -> ([f32; 3], [f32; 3], [f32; 3]) {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        let fwd = [cy * cp, sy * cp, sp];
        let r0 = [sy, -cy, 0.0];
        let u0 = cross(r0, fwd);
        let side = if self.mirror { -1.0 } else { 1.0 };
        let r0 = [r0[0] * side, r0[1] * side, 0.0];
        let (sr, cr) = self.roll.sin_cos();
        let right = [r0[0] * cr + u0[0] * sr, r0[1] * cr + u0[1] * sr, r0[2] * cr + u0[2] * sr];
        let up = [u0[0] * cr - r0[0] * sr, u0[1] * cr - r0[1] * sr, u0[2] * cr - r0[2] * sr];
        (fwd, right, up)
    }

    pub fn ray(&self, x: f32, y: f32, aspect: f32) -> [f32; 3] {
        let (f, r, u) = self.basis();
        let t = (self.fov_y * 0.5).tan();
        let d = [
            f[0] + (r[0] * x * aspect + u[0] * y) * t,
            f[1] + (r[1] * x * aspect + u[1] * y) * t,
            f[2] + (r[2] * x * aspect + u[2] * y) * t,
        ];
        let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        [d[0] / l, d[1] / l, d[2] / l]
    }
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

pub mod sprite_kind {
    pub const PLAYER_BODY: u8 = 0;
    pub const STALKER_ENTITY: u8 = 1;
    pub const HOLOGRAM_BEACON: u8 = 2;
    pub const SECURITY_GUARD: u8 = 3;
    pub const FLOATING_WISP: u8 = 4;
    pub const TORCH_FLAME: u8 = 5;
    pub const VFX_SPARK: u8 = 6;
    pub const VFX_FIREBALL: u8 = 7;
    pub const VFX_SMOKE: u8 = 8;
    pub const VFX_PORTAL_RING: u8 = 9;
    pub const NPC_FRIENDLY_BADGE: u8 = 10;
    pub const NPC_QUEST_STAR: u8 = 11;
    pub const VFX_HEAL_RING: u8 = 12;
    pub const VFX_ELECTRIC_ARC: u8 = 13;
    pub const VFX_WATER_SPLASH: u8 = 14;
    pub const VFX_DUST_PUFF: u8 = 15;
    pub const VFX_GRAPPLE_NODE: u8 = 16;
    pub const VFX_FROST_SHARD: u8 = 17;
    /// Built-in kinds; kinds added from data (`assets/sprites/*.png` or
    /// `AssetRegistry::add_sprite_kind`) take the ids from `COUNT` up.
    pub const COUNT: u8 = 18;
    /// Most sprite kinds, built-in and added (ids are `u8`).
    pub const MAX_KINDS: usize = 256;

    pub const ALL_NAMES: [(&str, u8); 18] = [
        ("player_body", PLAYER_BODY),
        ("stalker_entity", STALKER_ENTITY),
        ("hologram_beacon", HOLOGRAM_BEACON),
        ("security_guard", SECURITY_GUARD),
        ("floating_wisp", FLOATING_WISP),
        ("torch_flame", TORCH_FLAME),
        ("vfx_spark", VFX_SPARK),
        ("vfx_fireball", VFX_FIREBALL),
        ("vfx_smoke", VFX_SMOKE),
        ("vfx_portal_ring", VFX_PORTAL_RING),
        ("npc_friendly_badge", NPC_FRIENDLY_BADGE),
        ("npc_quest_star", NPC_QUEST_STAR),
        ("vfx_heal_ring", VFX_HEAL_RING),
        ("vfx_electric_arc", VFX_ELECTRIC_ARC),
        ("vfx_water_splash", VFX_WATER_SPLASH),
        ("vfx_dust_puff", VFX_DUST_PUFF),
        ("vfx_grapple_node", VFX_GRAPPLE_NODE),
        ("vfx_frost_shard", VFX_FROST_SHARD),
    ];

    /// Built-in kind by its snake_case name (`"vfx_spark"`); see `AssetRegistry::sprite_kind_id`
    /// for kinds added from data.
    pub fn from_name(name: &str) -> Option<u8> {
        let lower = name.trim().to_ascii_lowercase();
        ALL_NAMES.iter().find(|(n, _)| *n == lower).map(|&(_, id)| id)
    }
}

/// Size of one frame in the sprite atlas (pixels). Each kind has 4 frames (columns) x 3 facings
/// (rows: front, side, back); see `manifold_assets::sprite_atlas_with` for the layout.
pub const SPRITE_TILE_W: u32 = 64;
pub const SPRITE_TILE_H: u32 = 96;

/// Most billboard sprites drawn in one frame. The renderer keeps the first `MAX_SPRITES` of
/// the frame's list (and reports the rest as dropped), uploads them sorted by cell, and a ray
/// visiting a cell binary-searches that cell's run, so the cost of a cell does not depend on
/// the total. The G-buffer stores 16 bits of sprite index (8 in `index`, 8 in `extra`).
pub const MAX_SPRITES: usize = 1024;
pub const MAX_PLAYERS: usize = 4;
pub const NO_OWNER: u8 = 255;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpriteInst {
    pub cell: CellId,
    pub pos: [f32; 3],
    pub half_width: f32,
    pub height: f32,
    pub kind: u8,
    pub frame: u8,
    pub owner: u8,
    pub yaw: f32,
    pub glow: f32,
    pub alpha: f32,
    pub near_skip: f32,
    /// Colour multiplied into the sprite's atlas texels before shading, so it tints both the
    /// albedo and the glow (`0..1` per channel, sRGB like the atlas; stored as 8 bits per
    /// channel). White (the default) leaves the sprite exactly as drawn in the atlas.
    pub tint: [f32; 3],
}

impl Default for SpriteInst {
    fn default() -> Self {
        Self {
            cell: 0,
            pos: [0.5, 0.5, 0.0],
            half_width: 0.2,
            height: 0.4,
            kind: 0,
            frame: 0,
            owner: NO_OWNER,
            yaw: 0.0,
            glow: 0.0,
            alpha: 1.0,
            near_skip: 0.05,
            tint: [1.0; 3],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuSprite {
    pub pos: [f32; 4],
    pub shape: [f32; 4],
    /// `x` = cell, `y` = kind (bits 0..7) | owner (8..15), `z` = frame (0..7) | tint RGB8
    /// (8..31, red lowest), `w` = near-skip distance (`f32` bits).
    pub ids: [u32; 4],
}

/// Pack a `0..1` tint into 24 bits (red in the lowest byte).
fn pack_tint(t: [f32; 3]) -> u32 {
    let q = |c: f32| (c.clamp(0.0, 1.0) * 255.0).round() as u32;
    q(t[0]) | (q(t[1]) << 8) | (q(t[2]) << 16)
}

impl From<&SpriteInst> for GpuSprite {
    fn from(s: &SpriteInst) -> Self {
        Self {
            pos: [s.pos[0], s.pos[1], s.pos[2], s.height],
            shape: [s.half_width, s.yaw, s.glow, s.alpha],
            ids: [
                s.cell,
                (s.kind as u32) | ((s.owner as u32) << 8),
                (s.frame as u32) | (pack_tint(s.tint) << 8),
                s.near_skip.to_bits(),
            ],
        }
    }
}

/// Most placed decals drawn at once ([`PlacedDecal`]); the renderer drops the rest.
pub const MAX_PLACED_DECALS: usize = 4096;
/// Most placed decals drawn in one cell (all its surfaces together); the renderer keeps the first
/// ones in list order and `GameSession::place_decal` removes a full cell's oldest decal.
pub const MAX_DECALS_PER_CELL: usize = 32;

/// The surface of a cell a [`PlacedDecal`] is stamped on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DecalSurface {
    Floor,
    Ceiling,
    /// The wall slab on edge `0..4` (East, North, West, South), facing into the cell.
    Wall(u8),
}

impl DecalSurface {
    /// Code the shaders compare with: floor 0, ceiling 1, wall `e` is `2 + e`.
    pub fn code(self) -> u32 {
        match self {
            Self::Floor => 0,
            Self::Ceiling => 1,
            Self::Wall(e) => 2 + (e as u32 & 3),
        }
    }
}

/// A decal placed on a floor, ceiling or wall of a cell, in addition to the cell's own floor
/// decal (`Cell::decal`): bullet holes, blood, scorch marks. Upload a list of them with
/// `Renderer::upload_placed_decals`; `GameSession::place_decal` and `stamp_decal_at_hit` keep one.
///
/// `pos` is the decal's centre in the surface's coordinates, the ones the lighting pass shades
/// with: on the floor and ceiling the cell's `(x, y)`; on wall `e`, `(along, height)` where
/// `along` is `topo::edge_coords(e, p).1` (0..1, counter-clockwise seen from above) and `height`
/// is above the floor at that point. The image is drawn upright (its top toward `+y` on floors
/// and ceilings, up on walls) and unmirrored as seen from inside the cell, turned
/// counter-clockwise (as seen) by `rotation` radians; `size` is its width and height in cells.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlacedDecal {
    pub cell: CellId,
    pub surface: DecalSurface,
    pub pos: [f32; 2],
    pub size: [f32; 2],
    pub rotation: f32,
    /// Decal id: built-in (`consts::decal::*`) or added from data (`AssetRegistry::add_decal`).
    pub decal: u8,
    /// Colour multiplied into the image (`0..1`, sRGB like the atlas) and opacity (`w`).
    pub tint: [f32; 4],
}

impl Default for PlacedDecal {
    fn default() -> Self {
        Self {
            cell: 0,
            surface: DecalSurface::Floor,
            pos: [0.5, 0.5],
            size: [0.25, 0.25],
            rotation: 0.0,
            decal: crate::consts::decal::SCORCH_MARK,
            tint: [1.0; 4],
        }
    }
}

/// The decal surface and surface coordinates (see [`PlacedDecal::pos`]) of a point `pos` with
/// surface normal `normal`, both in `cell`'s chart, such as a ray or projectile hit. `None` when
/// the point is not on the cell's floor, ceiling or one of its wall slabs (a prop, a pillar, a
/// mesh, mid-air, an open edge).
pub fn decal_surface_at(
    world: &World,
    cell: CellId,
    pos: [f32; 3],
    normal: [f32; 3],
) -> Option<(DecalSurface, [f32; 2])> {
    if cell as usize >= world.len() {
        return None;
    }
    let c = world.cell(cell);
    let (x, y) = (pos[0], pos[1]);
    const TOL: f32 = 0.02;
    if normal[2] > 0.5 {
        return ((pos[2] - c.floor.at(x, y)).abs() < TOL).then_some((DecalSurface::Floor, [x, y]));
    }
    if normal[2] < -0.5 {
        return ((pos[2] - c.ceil.at(x, y)).abs() < TOL).then_some((DecalSurface::Ceiling, [x, y]));
    }
    // The wall whose inward normal (`-EDGE_N`) the hit normal follows most.
    let e = (0..4u8).max_by(|&a, &b| {
        let f =
            |e: u8| -(crate::topo::EDGE_N[e as usize][0] * normal[0] + crate::topo::EDGE_N[e as usize][1] * normal[1]);
        f(a).total_cmp(&f(b))
    })?;
    if c.edges[e as usize].kind == crate::world::EdgeKind::Open {
        return None;
    }
    let (depth, along) = crate::topo::edge_coords(e, [x, y]);
    (-TOL..=crate::consts::WALL_T + TOL)
        .contains(&depth)
        .then_some((DecalSurface::Wall(e), [along.clamp(0.0, 1.0), (pos[2] - c.floor.at(x, y)).max(0.0)]))
}

/// Built-in & asset-driven sound cue categories.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SoundKind {
    Footstep(u8),
    LightClick,
    LightBuzz,
    ImpactKnock,
    AgentStep,
    AgentAlert,
    Breath,
    GlitchPulse,
    StaticBurst,
    MarkerDrop,
    ObjectiveComplete,
    AmbientWhisper,
    SwitchToggle,
    InteractChime,
    AssetClip(u16),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SoundAt {
    pub kind: SoundKind,
    pub cell: CellId,
    pub pos: [f32; 2],
    pub gain: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SoundCue {
    pub kind: SoundKind,
    pub pan: f32,
    pub distance: f32,
    pub gain: f32,
}

/// Resolve a world-space sound emission across Euclidean or Non-Euclidean portals into stereo listener space.
pub fn hear(world: &World, listener: &Pose, at: &SoundAt, max_steps: u32) -> Option<SoundCue> {
    if at.cell == listener.cell {
        return Some(cue_from(listener, at.pos, at));
    }
    let mut best: Option<SoundCue> = None;
    let fwd = unfold_all(world, listener.cell, max_steps, 4096, pass_sight);
    for u in fwd.iter().filter(|u| u.cell == at.cell) {
        let cue = cue_from(listener, u.to_root.point(at.pos), at);
        if best.is_none_or(|b| cue.distance < b.distance) {
            best = Some(cue);
        }
    }
    let rev = unfold_all(world, at.cell, max_steps, 4096, pass_sight);
    for u in rev.iter().filter(|u| u.cell == listener.cell) {
        let cue = cue_from(listener, u.to_root.inverse().point(at.pos), at);
        if best.is_none_or(|b| cue.distance < b.distance) {
            best = Some(cue);
        }
    }
    best
}

/// Cells each flood of [`hear_within`] may unfold. A 64-cell range in a fully open world holds
/// about 12,900 cells; beyond the cap the farthest squares are left out.
const HEAR_WITHIN_MAX_CELLS: usize = 16384;

/// `hear` bounded by straight-line distance `max_dist` (cells) instead of portal steps: the
/// nearest image of the sound within `max_dist` of the listener, searched from both ends as
/// `hear` does. `None` beyond `max_dist` or without a sight path.
///
/// Distance is measured in the listener's unfolded chart, so in an open area the range is a
/// circle, not a diamond of cell crossings. A sound in the listener's own cell is measured
/// directly (as in `hear`) and is not heard when farther than `max_dist`. A non-finite or
/// negative `max_dist` hears nothing.
///
/// Each flood expands cells nearest first and stops at the nearest image found, so the cost
/// grows with the sound's distance (about `pi * d^2` cells for a sound `d` cells away in the
/// open), not with `max_dist`; a sound that is not heard costs the whole area within `max_dist`.
/// Where a cell appears more than once (portals, wrap-around), an appearance nearer than the one
/// found is looked for only through squares nearer than the one found, so the appearance used
/// can be farther than the nearest one, which `hear` can pick.
pub fn hear_within(world: &World, listener: &Pose, at: &SoundAt, max_dist: f32) -> Option<SoundCue> {
    hear_within_counted(world, listener, at, max_dist).0
}

/// [`hear_within`] plus the number of cells its floods expanded.
fn hear_within_counted(world: &World, listener: &Pose, at: &SoundAt, max_dist: f32) -> (Option<SoundCue>, usize) {
    if !max_dist.is_finite() || max_dist < 0.0 {
        return (None, 0);
    }
    if at.cell == listener.cell {
        let cue = cue_from(listener, at.pos, at);
        return ((cue.distance <= max_dist).then_some(cue), 0);
    }
    let from = [listener.x, listener.y];
    let (fwd, fwd_expanded) = nearest_image(world, listener.cell, from, at.cell, at.pos, max_dist);
    let mut best = fwd.map(|(_, x)| cue_from(listener, x.point(at.pos), at));
    // The reverse flood only has to beat the image already found.
    let reach = fwd.map_or(max_dist, |(d, _)| d);
    let (rev, rev_expanded) = nearest_image(world, at.cell, at.pos, listener.cell, from, reach);
    if let Some((_, x)) = rev {
        let cue = cue_from(listener, x.inverse().point(at.pos), at);
        if cue.distance <= max_dist && best.is_none_or(|b| cue.distance < b.distance) {
            best = Some(cue);
        }
    }
    (best, fwd_expanded + rev_expanded)
}

/// Best-first flood from `root` through sight-passable edges for the nearest appearance of
/// `target`: the transform placing `target` in `root`'s chart whose image of `target_pos` is
/// nearest `from` and within `max_dist`, with that distance; plus the number of cells expanded.
///
/// Cells are expanded nearest square first (distance from `from` to the cell's square in
/// `root`'s chart), and the search stops once the nearest unexpanded square is no nearer than
/// the best image found, so its cost grows with the distance of the sound, not with `max_dist`.
/// Until an image is found it covers every square within `max_dist` reachable through squares
/// within `max_dist`, as [`crate::topo::unfold_within`] does, so in a world where each cell has
/// one appearance the answer is the same as a full flood. At most [`HEAR_WITHIN_MAX_CELLS`]
/// cells are listed; the farthest squares are the ones left out.
fn nearest_image(
    world: &World,
    root: CellId,
    from: [f32; 2],
    target: CellId,
    target_pos: [f32; 2],
    max_dist: f32,
) -> (Option<(f32, crate::topo::Xf)>, usize) {
    use crate::topo::{Xf, image_key, square_distance, xf_of};
    use std::cmp::Reverse;
    if (root as usize) >= world.len() || !from[0].is_finite() || !from[1].is_finite() || max_dist.is_nan() {
        return (None, 0);
    }
    let image_dist = |x: &Xf| {
        let p = x.point(target_pos);
        ((p[0] - from[0]).powi(2) + (p[1] - from[1]).powi(2)).sqrt()
    };
    let mut best: Option<(f32, Xf)> = None;
    let consider = |best: &mut Option<(f32, Xf)>, cell: CellId, x: &Xf| {
        if cell == target {
            let d = image_dist(x);
            if d <= max_dist && best.is_none_or(|(b, _)| d < b) {
                *best = Some((d, *x));
            }
        }
    };
    let root_dist = square_distance(&Xf::IDENTITY, from);
    if root_dist > max_dist {
        return (None, 0);
    }
    consider(&mut best, root, &Xf::IDENTITY);
    // Square distances are finite and non-negative, so their bit patterns order like the values;
    // the push index breaks ties, so the order is deterministic.
    let mut nodes = vec![(root, Xf::IDENTITY)];
    let mut heap = std::collections::BinaryHeap::new();
    heap.push(Reverse((root_dist.to_bits(), 0u32)));
    let mut seen = std::collections::HashSet::new();
    seen.insert(image_key(root, &Xf::IDENTITY));
    let mut expanded = 0;
    'flood: while let Some(Reverse((dist_bits, i))) = heap.pop() {
        if best.is_some_and(|(b, _)| f32::from_bits(dist_bits) >= b) {
            break;
        }
        expanded += 1;
        let (cell, to_root) = nodes[i as usize];
        for e in 0..4u8 {
            let edge = &world.cell(cell).edges[e as usize];
            if !pass_sight(edge) {
                continue;
            }
            let next = xf_of(e, edge).inverse().then(&to_root);
            let d = square_distance(&next, from);
            if d > max_dist || !seen.insert(image_key(edge.to, &next)) {
                continue;
            }
            consider(&mut best, edge.to, &next);
            if nodes.len() >= HEAR_WITHIN_MAX_CELLS {
                break 'flood;
            }
            heap.push(Reverse((d.to_bits(), nodes.len() as u32)));
            nodes.push((edge.to, next));
        }
    }
    (best, expanded)
}

#[cfg(test)]
mod hear_within_cost {
    use super::*;

    /// The work of `hear_within` grows with how far the sound is, not with `max_dist` (#74).
    #[test]
    fn a_near_sound_expands_only_the_cells_around_it() {
        let mut b = crate::builder::WorldBuilder::new();
        let p = b.grid(80, 80);
        let w = b.finish(crate::world::LevelMeta::default());
        let listener = Pose::new(p.at(40, 40), 0.5, 0.5, 0.0);
        let at = SoundAt { kind: SoundKind::ImpactKnock, cell: p.at(45, 40), pos: [0.5, 0.5], gain: 1.0 };
        let (cue, expanded) = hear_within_counted(&w, &listener, &at, 64.0);
        let cue = cue.expect("a sound 5 cells away is heard");
        assert!((cue.distance - 5.0).abs() < 1.0e-3, "distance {}", cue.distance);
        // Each of the two floods expands the squares nearer than the sound: about pi * 5.7^2.
        let per_flood = (std::f32::consts::PI * 7.0 * 7.0).ceil() as usize + 50;
        assert!(
            expanded <= 2 * per_flood,
            "{expanded} cells expanded for a sound 5 cells away, bound {}",
            2 * per_flood
        );
    }
}

fn cue_from(listener: &Pose, p: [f32; 2], at: &SoundAt) -> SoundCue {
    let v = [p[0] - listener.x, p[1] - listener.y];
    let distance = (v[0] * v[0] + v[1] * v[1]).sqrt();
    let (s, c) = listener.yaw.sin_cos();
    let side = if listener.mirror { -1.0 } else { 1.0 };
    let right = [s * side, -c * side];
    let pan = if distance < 1.0e-4 { 0.0 } else { ((v[0] * right[0] + v[1] * right[1]) / distance).clamp(-1.0, 1.0) };
    SoundCue { kind: at.kind, pan, distance, gain: at.gain }
}

/// Selectable post-processing camera look profile.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PostProfile {
    /// Crisp ACES filmic HDR + subtle bloom (default for modern Euclidean 3D games).
    #[default]
    CleanModern,
    /// Warm cinema grade, soft halation bloom, subtle film grain & vignette.
    CinematicFilmic,
    /// Found-footage VHS camcorder look (chroma bleed, tracking jitter, OSD under tape).
    RetroCamcorder,
    /// Punchy high-contrast sci-fi grade with cool highlights and subtle chromatic fringe.
    HighContrastSciFi,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GameStatus {
    Title,
    #[default]
    Playing,
    Paused,
    GameOver,
    Victory,
}

/// How the frame is exposed. Stylised mode ignores the mode (`PostEffectsState::exposure` is a
/// plain multiplier, as before); physical mode exposes in EV100.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ExposureMode {
    /// Physical mode: Manual at `manifold_render::DEFAULT_PHYSICAL_EV100` (9.0), warned once.
    #[default]
    Fixed,
    /// Camera exposure value at ISO 100: exposure = 1 / (1.2 * 2^ev100).
    Manual { ev100: f32 },
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PostEffectsState {
    pub profile: PostProfile,
    pub time: f32,
    /// A multiplier applied after exposure in both models (exposure compensation in physical mode).
    pub exposure: f32,
    #[serde(default)]
    pub exposure_mode: ExposureMode,
    pub bloom_intensity: f32,
    pub glitch: f32,
    pub threat: f32,
    pub snow: f32,
    pub vignette: f32,
}

impl Default for PostEffectsState {
    fn default() -> Self {
        Self {
            profile: PostProfile::CleanModern,
            time: 0.0,
            exposure: 1.0,
            exposure_mode: ExposureMode::Fixed,
            bloom_intensity: 0.18,
            glitch: 0.0,
            threat: 0.0,
            snow: 0.0,
            vignette: 0.22,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HudState {
    pub title: String,
    pub status: GameStatus,
    pub level: u32,
    pub elapsed_secs: f32,
    pub health: f32,
    pub stamina: f32,
    pub battery: f32,
    pub zoom: f32,
    pub flashlight_on: bool,
    pub crouched: bool,
    pub mirrored: bool,
    pub crosshair: bool,
    /// Which built-in HUD panels are drawn. All on by default. A level load builds a new session,
    /// so a game sets these again in `on_level_loaded`.
    #[serde(default)]
    pub panels: HudPanels,
    /// Title and subtitle of the Game Over panel. `None` (the default) draws the built-in
    /// "SIGNAL LOST" panel, whose subtitle mentions `[F9]` only when the session belongs to a
    /// `LevelManager`. An empty subtitle draws the title alone. Hide the panel with
    /// `panels.status_modal = false`.
    #[serde(default)]
    pub game_over_text: Option<StatusText>,
    /// Title and subtitle of the Victory panel. `None` (the default) draws the built-in
    /// "SECTOR CLEARED" panel, whose subtitle mentions `[F6]` only when the session belongs to a
    /// `LevelManager`. An empty subtitle draws the title alone. Hide the panel with
    /// `panels.status_modal = false`.
    #[serde(default)]
    pub victory_text: Option<StatusText>,
    pub objective_text: String,
    pub status_line: String,
    pub message: Option<String>,
    /// Hide the built-in combat panels: the same as switching off compass, minimap, telemetry,
    /// vitals and weapon dock in `panels` (`HudPanels::MINIMAL`, ANDed with `panels`). The vitals
    /// card also carries stamina, flashlight battery and crouch state, and the weapon dock the
    /// item list and the NPC / quest counter, so those go too. The title / objective card, the
    /// crosshair, toasts, the interaction prompt, dialogue, the Game Over / Victory panel and the
    /// game's own HUD elements stay. For games that are not about fighting. Default `false`.
    #[serde(default)]
    pub minimal: bool,
}

impl Default for HudState {
    fn default() -> Self {
        Self {
            title: String::from("MANIFOLD ENGINE"),
            status: GameStatus::Playing,
            level: 1,
            elapsed_secs: 0.0,
            health: 1.0,
            stamina: 1.0,
            battery: 1.0,
            zoom: 1.0,
            flashlight_on: false,
            crouched: false,
            mirrored: false,
            crosshair: true,
            panels: HudPanels::default(),
            game_over_text: None,
            victory_text: None,
            objective_text: String::new(),
            status_line: String::new(),
            message: None,
            minimal: false,
        }
    }
}

/// Which built-in HUD panels are drawn (`HudState::panels`). All on by default.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(default)]
pub struct HudPanels {
    /// Top-left title / objective card (or the camcorder REC badge in its place).
    pub title_card: bool,
    /// Top-centre compass strip.
    pub compass: bool,
    /// Top-right radar. Drawn only when the player's Minimap setting is on as well.
    pub minimap: bool,
    /// BGM / FPS pills. Drawn only when the player's Telemetry setting is on as well.
    pub telemetry: bool,
    /// Bottom-left HP / STAMINA / LIGHT / GROUNDED card.
    pub vitals: bool,
    /// Bottom-right weapon, magazine, NPCS / QUESTS and ITEMS dock.
    pub weapon_dock: bool,
    /// Centre-top message toast (`HudState::message`).
    pub messages: bool,
    /// The "E Collect ..." interaction prompt.
    pub interact_prompt: bool,
    /// The Game Over / Victory panel.
    pub status_modal: bool,
}

impl Default for HudPanels {
    fn default() -> Self {
        Self::ALL
    }
}

impl HudPanels {
    /// Every panel on (the default).
    pub const ALL: Self = Self {
        title_card: true,
        compass: true,
        minimap: true,
        telemetry: true,
        vitals: true,
        weapon_dock: true,
        messages: true,
        interact_prompt: true,
        status_modal: true,
    };
    /// Every panel off.
    pub const NONE: Self = Self {
        title_card: false,
        compass: false,
        minimap: false,
        telemetry: false,
        vitals: false,
        weapon_dock: false,
        messages: false,
        interact_prompt: false,
        status_modal: false,
    };
    /// What `HudState::minimal` shows: `ALL` without compass, minimap, telemetry, vitals and
    /// weapon dock (title card, crosshair, toasts, prompt, status panel and `hud_custom` stay).
    pub const MINIMAL: Self = Self {
        title_card: true,
        compass: false,
        minimap: false,
        telemetry: false,
        vitals: false,
        weapon_dock: false,
        messages: true,
        interact_prompt: true,
        status_modal: true,
    };

    /// Each bit of `self` AND the same bit of `other`.
    fn and(self, other: Self) -> Self {
        Self {
            title_card: self.title_card && other.title_card,
            compass: self.compass && other.compass,
            minimap: self.minimap && other.minimap,
            telemetry: self.telemetry && other.telemetry,
            vitals: self.vitals && other.vitals,
            weapon_dock: self.weapon_dock && other.weapon_dock,
            messages: self.messages && other.messages,
            interact_prompt: self.interact_prompt && other.interact_prompt,
            status_modal: self.status_modal && other.status_modal,
        }
    }
}

/// Title and subtitle of the Game Over or Victory panel (`HudState::game_over_text` / `victory_text`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct StatusText {
    pub title: String,
    pub subtitle: String,
}

impl HudState {
    /// The panels actually drawn: `panels`, with the `MINIMAL` set switched off when `minimal`
    /// (each bit is `panels.bit && MINIMAL.bit`), else `panels` unchanged.
    pub fn effective_panels(&self) -> HudPanels {
        if self.minimal { self.panels.and(HudPanels::MINIMAL) } else { self.panels }
    }
}
